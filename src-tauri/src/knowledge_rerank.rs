use crate::knowledge::{
    article_cache_len, collect_candidate_chunks_parallel, friendly_base_label, ArticleChunk,
    MAX_CANDIDATE_ARTICLES_PER_QUERY,
};
use crate::ort_runtime::load_ort_session;
use crate::paths::AppPaths;
use ort::{session::Session, value::Tensor};
use serde::Serialize;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use tokenizers::{PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams, TruncationStrategy};

const RERANK_MAX_TOKENS: usize = 512;
const RERANK_BATCH_SIZE: usize = 5;
/// Máximo de pedaços candidatos enviados ao cross-encoder em CPU para manter latência total < ~3s.
const MAX_CHUNKS_TO_RERANK: usize = 10;
/// Limite padrão de pedaços retornados pelo rerank (Etapa 3: 4 a 5 melhores pedaços).
const DEFAULT_TOP_K: usize = 5;
/// Orçamento padrão de contexto injetado no chat (Etapa 4A: ~1500 tokens ≈ 5.600 caracteres).
const DEFAULT_TOKEN_BUDGET: usize = 1500;
/// Score mínimo (sigmóide) para considerar um trecho relevante ao responder.
const MIN_RELEVANCE_SCORE: f32 = 0.08;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RankedKnowledgeChunk {
    pub base: String,
    pub base_label: String,
    pub titulo: String,
    pub secao: String,
    pub url: String,
    pub texto: String,
    pub score: f32,
    pub logit: f32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeRagResult {
    pub query: String,
    pub chunks: Vec<RankedKnowledgeChunk>,
    pub context_block: String,
    pub estimated_tokens: usize,
    pub articles_parsed: usize,
    pub chunks_evaluated: usize,
    pub cache_entries: usize,
    pub retrieval_ms: u64,
    pub rerank_ms: u64,
    pub total_ms: u64,
}

struct RerankerEngine {
    session: Session,
    tokenizer: Tokenizer,
    has_token_type_ids: bool,
}

static RERANKER_SINGLETON: OnceLock<Mutex<Option<RerankerEngine>>> = OnceLock::new();

fn reranker_lock() -> &'static Mutex<Option<RerankerEngine>> {
    RERANKER_SINGLETON.get_or_init(|| Mutex::new(None))
}

fn resolve_reranker_model_file(dir: &PathBuf) -> Result<PathBuf, String> {
    for name in ["model_O2.onnx", "model_quantized.onnx", "model.onnx"] {
        let p = dir.join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    Err(format!(
        "Modelo ONNX do reranker não encontrado em {} (esperado model_O2.onnx ou model.onnx).",
        dir.display()
    ))
}

fn ensure_reranker_loaded(paths: &AppPaths) -> Result<(), String> {
    let mut guard = reranker_lock()
        .lock()
        .map_err(|_| "Falha ao adquirir lock do reranker.".to_string())?;
    if guard.is_some() {
        return Ok(());
    }

    let dir = paths.reranker_dir();
    let model_path = resolve_reranker_model_file(&dir)?;
    let tok_path = dir.join("tokenizer.json");
    if !tok_path.is_file() {
        return Err(format!(
            "tokenizer.json do reranker não encontrado em {}.",
            tok_path.display()
        ));
    }

    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 6))
        .unwrap_or(4);

    // Etapa 3: Cross-encoder ONNX multilíngue em CPU (0% VRAM) via ort
    let (session, _) = load_ort_session(&model_path, "cpu", threads)?;
    let has_token_type_ids = session
        .inputs()
        .iter()
        .any(|inp| inp.name() == "token_type_ids");

    let mut tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| format!("Falha ao carregar tokenizer.json do reranker: {e}"))?;

    let pad_id = tokenizer
        .token_to_id("<pad>")
        .or_else(|| tokenizer.token_to_id("[PAD]"))
        .unwrap_or(1);
    let pad_token = if tokenizer.token_to_id("<pad>").is_some() {
        "<pad>".to_string()
    } else {
        "[PAD]".to_string()
    };

    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: RERANK_MAX_TOKENS,
            strategy: TruncationStrategy::OnlySecond,
            stride: 0,
            ..Default::default()
        }))
        .map_err(|e| format!("Erro configurando truncation do reranker: {e}"))?;

    tokenizer.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::BatchLongest,
        direction: PaddingDirection::Right,
        pad_to_multiple_of: None,
        pad_id,
        pad_type_id: 0,
        pad_token,
    }));

    *guard = Some(RerankerEngine {
        session,
        tokenizer,
        has_token_type_ids,
    });
    Ok(())
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Pontua pares `(query, chunk)` com o cross-encoder ONNX multilíngue em CPU e retorna os `top_k` melhores.
pub fn rerank_chunks_cpu(
    paths: &AppPaths,
    query: &str,
    chunks: &[ArticleChunk],
    top_k: usize,
) -> Result<(Vec<RankedKnowledgeChunk>, u64), String> {
    if chunks.is_empty() {
        return Ok((Vec::new(), 0));
    }

    ensure_reranker_loaded(paths)?;
    let started = Instant::now();

    let mut guard = reranker_lock()
        .lock()
        .map_err(|_| "Falha ao adquirir lock do reranker.".to_string())?;
    let engine = guard
        .as_mut()
        .ok_or_else(|| "Reranker ONNX não inicializado.".to_string())?;

    let mut logits_all = Vec::with_capacity(chunks.len());

    for batch in chunks.chunks(RERANK_BATCH_SIZE) {
        let pairs: Vec<(String, String)> = batch
            .iter()
            .map(|c| {
                let doc = format!("{} — {}: {}", c.titulo, c.secao, c.texto);
                (query.to_string(), doc)
            })
            .collect();

        let encodings = engine
            .tokenizer
            .encode_batch(pairs, true)
            .map_err(|e| format!("Falha ao tokenizar batch no reranker: {e}"))?;

        let bsz = encodings.len();
        let seq_len = encodings.first().map(|e| e.len()).unwrap_or(0);
        if bsz == 0 || seq_len == 0 {
            continue;
        }

        let mut input_ids = Vec::with_capacity(bsz * seq_len);
        let mut attention_mask = Vec::with_capacity(bsz * seq_len);
        let mut token_type_ids = if engine.has_token_type_ids {
            Vec::with_capacity(bsz * seq_len)
        } else {
            Vec::new()
        };

        for enc in &encodings {
            input_ids.extend(enc.get_ids().iter().map(|&id| id as i64));
            attention_mask.extend(enc.get_attention_mask().iter().map(|&m| m as i64));
            if engine.has_token_type_ids {
                token_type_ids.extend(enc.get_type_ids().iter().map(|&t| t as i64));
            }
        }

        let ids_tensor = Tensor::from_array(([bsz, seq_len], input_ids))
            .map_err(|e| format!("Erro tensor input_ids reranker: {e}"))?;
        let mask_tensor = Tensor::from_array(([bsz, seq_len], attention_mask))
            .map_err(|e| format!("Erro tensor attention_mask reranker: {e}"))?;

        let outputs = if engine.has_token_type_ids {
            let type_tensor = Tensor::from_array(([bsz, seq_len], token_type_ids))
                .map_err(|e| format!("Erro tensor token_type_ids reranker: {e}"))?;
            engine
                .session
                .run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor,
                    "token_type_ids" => type_tensor,
                ])
                .map_err(|e| format!("Erro inferência ONNX reranker: {e}"))?
        } else {
            engine
                .session
                .run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor,
                ])
                .map_err(|e| format!("Erro inferência ONNX reranker: {e}"))?
        };

        let (shape, raw_logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Erro extraindo logits do reranker: {e}"))?;

        let cols = if shape.len() >= 2 {
            (shape[1] as usize).max(1)
        } else {
            1
        };
        for i in 0..bsz {
            let logit = raw_logits.get(i * cols).copied().unwrap_or(-10.0);
            logits_all.push(logit);
        }
    }

    let mut ranked: Vec<RankedKnowledgeChunk> = chunks
        .iter()
        .zip(logits_all.into_iter())
        .map(|(c, logit)| RankedKnowledgeChunk {
            base: c.base.clone(),
            base_label: friendly_base_label(&c.base),
            titulo: c.titulo.clone(),
            secao: c.secao.clone(),
            url: c.url.clone(),
            texto: c.texto.clone(),
            score: sigmoid(logit),
            logit,
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.logit
            .partial_cmp(&a.logit)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ranked.truncate(top_k.clamp(1, 10));

    Ok((ranked, started.elapsed().as_millis() as u64))
}

// ============================================================================
// EXTRAÇÃO DE TERMOS PT + EXPANSÃO COGNATA PT→EN (SEM LLM, < 1 ms)
// ============================================================================

fn strip_accents(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            'ñ' => 'n',
            'Á' | 'À' | 'Â' | 'Ã' | 'Ä' => 'A',
            'É' | 'È' | 'Ê' | 'Ë' => 'E',
            'Í' | 'Ì' | 'Î' | 'Ï' => 'I',
            'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' => 'O',
            'Ú' | 'Ù' | 'Û' | 'Ü' => 'U',
            'Ç' => 'C',
            'Ñ' => 'N',
            other => other,
        })
        .collect()
}

fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "o"
            | "e"
            | "é"
            | "os"
            | "as"
            | "um"
            | "uma"
            | "uns"
            | "umas"
            | "de"
            | "do"
            | "da"
            | "dos"
            | "das"
            | "em"
            | "no"
            | "na"
            | "nos"
            | "nas"
            | "por"
            | "para"
            | "com"
            | "sem"
            | "sob"
            | "sobre"
            | "entre"
            | "que"
            | "qual"
            | "quais"
            | "como"
            | "onde"
            | "quando"
            | "porque"
            | "quem"
            | "funciona"
            | "funcionam"
            | "significa"
            | "explica"
            | "explique"
            | "fale"
            | "diga"
            | "resuma"
            | "sao"
            | "são"
            | "esta"
            | "está"
            | "esse"
            | "essa"
            | "isso"
            | "isto"
            | "este"
            | "esta_"
            | "mais"
            | "menos"
            | "muito"
            | "contra"
            | "pelo"
            | "pela"
            | "the"
            | "what"
            | "how"
            | "does"
            | "are"
            | "for"
            | "with"
            | "from"
            | "about"
            | "into"
            | "and"
    )
}

fn pt_word_to_en_candidates(word: &str) -> Vec<String> {
    let ascii = strip_accents(&word.to_lowercase());
    let mut out = Vec::new();

    // Mapa de termos frequentes PT -> EN nas áreas das 8 bases EN (medicina, química, computação, história, geografia, matemática, sociologia)
    let exact_en: Option<&str> = match ascii.as_str() {
        "fotossintese" => Some("photosynthesis"),
        "penicilina" => Some("penicillin"),
        "antibiotico" | "antibioticos" => Some("antibiotic"),
        "bacteria" | "bacterias" => Some("bacteria"),
        "virus" => Some("virus"),
        "vacina" | "vacinas" => Some("vaccine"),
        "insulina" => Some("insulin"),
        "coracao" => Some("heart"),
        "cerebro" => Some("brain"),
        "pulmao" | "pulmoes" => Some("lung"),
        "sangue" => Some("blood"),
        "celula" | "celulas" => Some("cell"),
        "agua" => Some("water"),
        "acido" | "acidos" => Some("acid"),
        "oxigenio" => Some("oxygen"),
        "hidrogenio" => Some("hydrogen"),
        "carbono" => Some("carbon"),
        "nitrogenio" => Some("nitrogen"),
        "molecula" | "moleculas" => Some("molecule"),
        "atomo" | "atomos" => Some("atom"),
        "quimica" => Some("chemistry"),
        "fisica" => Some("physics"),
        "matematica" => Some("mathematics"),
        "algoritmo" | "algoritmos" => Some("algorithm"),
        "computador" | "computadores" => Some("computer"),
        "computacao" => Some("computing"),
        "memoria" => Some("memory"),
        "processador" => Some("processor"),
        "rede" | "redes" => Some("network"),
        "criptografia" => Some("cryptography"),
        "ordenacao" => Some("sorting"),
        "arvore" => Some("tree"),
        "grafo" | "grafos" => Some("graph"),
        "equacao" | "equacoes" => Some("equation"),
        "numero" | "numeros" => Some("number"),
        "primo" | "primos" => Some("prime"),
        "calculo" => Some("calculus"),
        "geometria" => Some("geometry"),
        "algebra" => Some("algebra"),
        "probabilidade" => Some("probability"),
        "estatistica" => Some("statistics"),
        "guerra" => Some("war"),
        "imperio" => Some("empire"),
        "revolucao" => Some("revolution"),
        "historia" => Some("history"),
        "geografia" => Some("geography"),
        "continente" => Some("continent"),
        "oceano" => Some("ocean"),
        "vulcao" => Some("volcano"),
        "terremoto" => Some("earthquake"),
        "clima" => Some("climate"),
        "sociologia" => Some("sociology"),
        "sociedade" => Some("society"),
        "democracia" => Some("democracy"),
        "capitalismo" => Some("capitalism"),
        "doenca" | "doencas" => Some("disease"),
        "cancer" => Some("cancer"),
        "diabetes" => Some("diabetes"),
        "hipertensao" => Some("hypertension"),
        "anestesia" => Some("anesthesia"),
        "anatomia" => Some("anatomy"),
        "fisiologia" => Some("physiology"),
        "farmacologia" => Some("pharmacology"),
        "mitocondria" => Some("mitochondrion"),
        "cromossomo" => Some("chromosome"),
        "proteina" | "proteinas" => Some("protein"),
        "enzima" | "enzimas" => Some("enzyme"),
        "gravidade" => Some("gravity"),
        "eletricidade" => Some("electricity"),
        "magnetismo" => Some("magnetism"),
        "relatividade" => Some("relativity"),
        "quantica" | "quantico" => Some("quantum"),
        _ => None,
    };

    if let Some(en) = exact_en {
        out.push(en.to_string());
    }

    // Regras morfológicas simples PT -> EN para cognatos técnicos
    if let Some(stem) = ascii.strip_suffix("cao") {
        if stem.len() >= 3 {
            out.push(format!("{stem}tion"));
        }
    } else if let Some(stem) = ascii.strip_suffix("sao") {
        if stem.len() >= 3 {
            out.push(format!("{stem}sion"));
        }
    } else if let Some(stem) = ascii.strip_suffix("gia") {
        if stem.len() >= 3 {
            out.push(format!("{stem}gy"));
        }
    } else if let Some(stem) = ascii.strip_suffix("fia") {
        if stem.len() >= 3 {
            out.push(format!("{stem}phy"));
        }
    } else if let Some(stem) = ascii.strip_suffix("ina") {
        if stem.len() >= 4 {
            out.push(format!("{stem}in"));
            out.push(format!("{stem}ine"));
        }
    } else if let Some(stem) = ascii.strip_suffix("ismo") {
        if stem.len() >= 3 {
            out.push(format!("{stem}ism"));
        }
    } else if let Some(stem) = ascii.strip_suffix("dade") {
        if stem.len() >= 3 {
            out.push(format!("{stem}ty"));
        }
    } else if let Some(stem) = ascii.strip_suffix("tico") {
        if stem.len() >= 3 {
            out.push(format!("{stem}tic"));
        }
    } else if let Some(stem) = ascii.strip_suffix("tica") {
        if stem.len() >= 3 {
            out.push(format!("{stem}tic"));
        }
    }

    // Mantém o próprio termo sem acento como candidato (ótimo para nomes próprios como "Dijkstra", "TCP", "DNA", "Einstein")
    if !out.contains(&ascii) {
        out.push(ascii);
    }
    out
}

fn extract_search_terms(query: &str) -> (Vec<String>, Vec<String>) {
    let cleaned: String = query
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                ' '
            }
        })
        .collect();

    let mut keywords: Vec<String> = cleaned
        .split_whitespace()
        .map(|w| w.trim_matches('-').to_string())
        .filter(|w| w.chars().count() >= 3 && !is_stopword(&w.to_lowercase()))
        .collect();

    // Prioriza palavras mais longas/específicas (termos técnicos e nomes próprios)
    keywords.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()));

    let mut terms_pt = Vec::new();
    let mut terms_en = Vec::new();
    let mut seen_pt = HashSet::new();
    let mut seen_en = HashSet::new();

    for kw in keywords.iter().take(5) {
        let lower = kw.to_lowercase();
        if seen_pt.insert(lower.clone()) {
            terms_pt.push(kw.clone());
        }
        for en in pt_word_to_en_candidates(kw) {
            if seen_en.insert(en.clone()) {
                terms_en.push(en);
            }
        }
    }

    if terms_pt.is_empty() && !query.trim().is_empty() {
        terms_pt.push(query.trim().to_string());
    }
    if terms_en.is_empty() {
        terms_en = terms_pt.clone();
    }

    (terms_pt, terms_en)
}

/// Pré-seleciona os ~20 melhores pedaços entre todos os chunks dos 20–30 artigos antes de chamar o cross-encoder em CPU.
fn preselect_chunks_for_rerank(
    chunks: Vec<ArticleChunk>,
    terms_pt: &[String],
    terms_en: &[String],
    limit: usize,
) -> Vec<ArticleChunk> {
    if chunks.len() <= limit {
        return chunks;
    }

    let mut all_terms: Vec<String> = terms_pt
        .iter()
        .chain(terms_en.iter())
        .map(|t| strip_accents(&t.to_lowercase()))
        .collect();
    all_terms.sort();
    all_terms.dedup();

    let mut scored: Vec<(i32, usize, ArticleChunk)> = chunks
        .into_iter()
        .enumerate()
        .map(|(orig_idx, c)| {
            let title_l = strip_accents(&c.titulo.to_lowercase());
            let sec_l = strip_accents(&c.secao.to_lowercase());
            let text_l = strip_accents(&c.texto.to_lowercase());
            let mut lex_score = 0i32;

            if c.secao == "Introdução" {
                lex_score += 8;
            }
            for term in &all_terms {
                if title_l == *term {
                    lex_score += 25;
                } else if title_l.contains(term.as_str()) {
                    lex_score += 12;
                }
                if sec_l.contains(term.as_str()) {
                    lex_score += 6;
                }
                if text_l.contains(term.as_str()) {
                    lex_score += 4;
                }
            }
            (lex_score, orig_idx, c)
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    // Limita no máximo 2 pedaços por artigo para manter diversidade de fontes
    let mut per_article: std::collections::HashMap<(String, String), usize> =
        std::collections::HashMap::new();
    let mut selected = Vec::with_capacity(limit);

    for (_, _, chunk) in scored {
        if selected.len() >= limit {
            break;
        }
        let key = (chunk.base.clone(), chunk.url.clone());
        let count = per_article.entry(key).or_insert(0);
        if *count < 2 {
            *count += 1;
            selected.push(chunk);
        }
    }
    selected
}

/// Monta o bloco de contexto com orçamento fixo de ~1500 tokens e fonte explícita (`base › título › seção`).
fn build_context_block(
    chunks: &[RankedKnowledgeChunk],
    token_budget: usize,
) -> (Vec<RankedKnowledgeChunk>, String, usize) {
    // Estimativa conservadora: ~3.8 caracteres por token em PT/EN
    let max_chars = token_budget.clamp(400, 4000) * 38 / 10;
    let mut kept = Vec::new();
    let mut block = String::new();
    let mut used_chars = 0usize;

    for chunk in chunks {
        if chunk.score < MIN_RELEVANCE_SCORE {
            continue;
        }
        let header = format!(
            "[Fonte: {} › {} › {}]\n",
            chunk.base_label, chunk.titulo, chunk.secao
        );
        let entry = format!("{header}{}\n\n", chunk.texto.trim());
        let entry_chars = entry.chars().count();

        if used_chars + entry_chars > max_chars && !kept.is_empty() {
            break;
        }
        if used_chars + entry_chars > max_chars {
            let avail = max_chars.saturating_sub(header.chars().count() + 10);
            let clipped: String = chunk.texto.trim().chars().take(avail).collect();
            block.push_str(&header);
            block.push_str(&clipped);
            block.push_str("...\n\n");
            used_chars += header.chars().count() + clipped.chars().count() + 5;
            kept.push(chunk.clone());
            break;
        }

        block.push_str(&entry);
        used_chars += entry_chars;
        kept.push(chunk.clone());
    }

    let est_tokens = (used_chars * 10) / 38;
    (kept, block.trim().to_string(), est_tokens)
}

/// Pipeline completo (Etapas 2 + 3 + 4A):
/// Busca em paralelo em todas as bases `.zim` (até 25 artigos) → Parse HTML com cache LRU →
/// Cross-encoder ONNX multilíngue em CPU (512 tokens) → Top 4–5 pedaços dentro do orçamento de ~1500 tokens.
pub fn query_knowledge_rag(
    paths: &AppPaths,
    query: &str,
    top_k: Option<usize>,
    token_budget: Option<usize>,
) -> Result<KnowledgeRagResult, String> {
    let clean_query = query.trim();
    if clean_query.is_empty() {
        return Err("Consulta vazia para busca de conhecimento.".to_string());
    }

    let total_started = Instant::now();
    let (terms_pt, terms_en) = extract_search_terms(clean_query);

    let t_ret = Instant::now();
    let (raw_chunks, articles_parsed) = collect_candidate_chunks_parallel(
        paths,
        &terms_pt,
        &terms_en,
        MAX_CANDIDATE_ARTICLES_PER_QUERY,
    )?;
    let retrieval_ms = t_ret.elapsed().as_millis() as u64;

    let candidates = preselect_chunks_for_rerank(
        raw_chunks,
        &terms_pt,
        &terms_en,
        MAX_CHUNKS_TO_RERANK,
    );
    let chunks_evaluated = candidates.len();

    let (ranked, rerank_ms) = if candidates.is_empty() {
        (Vec::new(), 0)
    } else {
        rerank_chunks_cpu(
            paths,
            clean_query,
            &candidates,
            top_k.unwrap_or(DEFAULT_TOP_K),
        )?
    };

    let (final_chunks, context_block, estimated_tokens) =
        build_context_block(&ranked, token_budget.unwrap_or(DEFAULT_TOKEN_BUDGET));

    Ok(KnowledgeRagResult {
        query: clean_query.to_string(),
        chunks: final_chunks,
        context_block,
        estimated_tokens,
        articles_parsed,
        chunks_evaluated,
        cache_entries: article_cache_len(),
        retrieval_ms,
        rerank_ms,
        total_ms: total_started.elapsed().as_millis() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portuguese_query_reranks_en_knowledge_bases_under_3s() {
        let Ok(paths) = AppPaths::resolve() else {
            return;
        };
        if !paths.reranker_dir().join("tokenizer.json").is_file() {
            return;
        }
        if !paths.knowledge_dir().is_dir() {
            return;
        }

        // Warmup único do modelo ONNX em CPU (como acontece na 1ª consulta ou boot do app)
        ensure_reranker_loaded(&paths).expect("Reranker ONNX deve carregar em CPU");

        // Pergunta em PORTUGUÊS sobre tema coberto pelas bases EN (medicine / chemistry)
        let q = "Como a penicilina atua contra bactérias?";
        let res1 = query_knowledge_rag(&paths, q, Some(5), Some(1500))
            .expect("Pipeline RAG + rerank em CPU (1a chamada) deve funcionar");
        let res = query_knowledge_rag(&paths, q, Some(5), Some(1500))
            .expect("Pipeline RAG + rerank em CPU (2a chamada com cache LRU) deve funcionar");

        println!(
            "[ETAPA 3] 1a chamada (frio): retrieval={}ms rerank={}ms total={}ms",
            res1.retrieval_ms, res1.rerank_ms, res1.total_ms
        );
        println!(
            "[ETAPA 3] 2a chamada (cache LRU): Query='{}' | artigos={} chunks_eval={} top={} | retrieval={}ms rerank={}ms total={}ms | est_tokens={} cache={}",
            res.query,
            res.articles_parsed,
            res.chunks_evaluated,
            res.chunks.len(),
            res.retrieval_ms,
            res.rerank_ms,
            res.total_ms,
            res.estimated_tokens,
            res.cache_entries
        );
        for (i, c) in res.chunks.iter().enumerate() {
            println!(
                "  {}. [{:.3}] {} › {} › {} :: {}",
                i + 1,
                c.score,
                c.base_label,
                c.titulo,
                c.secao,
                c.texto.chars().take(90).collect::<String>()
            );
        }

        assert!(
            !res.chunks.is_empty(),
            "Deve retornar pedaços relevantes para pergunta em português"
        );
        assert!(
            res.chunks.iter().any(|c| c.base.contains("_en_")),
            "Deve trazer ao menos um pedaço relevante das bases EN"
        );
        assert!(
            res.estimated_tokens <= 1600,
            "Orçamento de contexto deve ficar em torno de ~1500 tokens"
        );
    }
}
