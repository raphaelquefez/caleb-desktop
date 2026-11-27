use crate::paths::{sanitize_filename, AppPaths};
use ego_tree::NodeRef;
use lru::LruCache;
use regex::Regex;
use scraper::{Html, Node};
use serde::Serialize;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

const ZIM_MAGIC_NUMBER: u32 = 0x044d_495a;
const ZIM_HEADER_SIZE: usize = 80;
const REDIRECT_MIME_TYPE: u16 = 0xffff;
const LINK_TARGET_MIME_TYPE: u16 = 0xfffe;
const DELETED_MIME_TYPE: u16 = 0xfffd;

/// Capacidade do cache LRU de artigos já parseados (evita re-descompactar e re-parsear HTML).
const ARTICLE_LRU_CAPACITY: usize = 256;
/// Alvo de palavras por pedaço (chunk) conforme Etapa 2 (~250 a 300 palavras).
const CHUNK_TARGET_WORDS: usize = 250;
const CHUNK_MAX_WORDS: usize = 280;
/// Limite de artigos candidatos processados por consulta (Etapa 2: 20 a 30 primeiros artigos).
pub const MAX_CANDIDATE_ARTICLES_PER_QUERY: usize = 20;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ZimLibraryInfo {
    pub filename: String,
    pub path: String,
    pub size_mb: f64,
    pub major_version: u16,
    pub minor_version: u16,
    pub article_count: u32,
    pub cluster_count: u32,
    pub title: Option<String>,
    pub language: Option<String>,
    pub date: Option<String>,
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeSearchHit {
    pub zim_file: String,
    pub title: String,
    pub url: String,
    pub namespace: String,
    pub mime_type: String,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeSearchResponse {
    pub query: String,
    pub zim_file: String,
    pub elapsed_ms: u64,
    pub total_returned: usize,
    pub results: Vec<KnowledgeSearchHit>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ArticleSection {
    pub titulo: String,
    pub texto: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ArticleChunk {
    pub base: String,
    pub titulo: String,
    pub secao: String,
    pub url: String,
    pub texto: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct KnowledgeArticle {
    pub base: String,
    pub zim_file: String,
    pub titulo: String,
    pub title: String,
    pub url: String,
    pub mime_type: String,
    pub secoes: Vec<ArticleSection>,
    pub chunks: Vec<ArticleChunk>,
    pub content: String,
    pub truncated: bool,
    pub from_cache: bool,
    pub elapsed_ms: u64,
}

// Cache LRU global de artigos já parseados: chave = (base_filename, url)
static ARTICLE_CACHE: OnceLock<Mutex<LruCache<(String, String), KnowledgeArticle>>> =
    OnceLock::new();

fn article_cache() -> &'static Mutex<LruCache<(String, String), KnowledgeArticle>> {
    ARTICLE_CACHE.get_or_init(|| {
        Mutex::new(LruCache::new(
            NonZeroUsize::new(ARTICLE_LRU_CAPACITY).unwrap(),
        ))
    })
}

pub fn article_cache_len() -> usize {
    article_cache().lock().map(|c| c.len()).unwrap_or(0)
}

/// Nome amigável curto para exibir a base como fonte (ex: `wikipedia_en_medicine_nopic_2026-10.zim` -> `Wikipedia EN · Medicine`).
pub fn friendly_base_label(filename: &str) -> String {
    let lower = filename.to_ascii_lowercase();
    if lower.contains("wikipedia_pt") {
        return "Wikipédia PT".to_string();
    }
    if lower.contains("wikiversity") {
        return "Wikiversity EN".to_string();
    }
    if lower.contains("chemistry") {
        return "Wikipedia EN · Chemistry".to_string();
    }
    if lower.contains("computer") {
        return "Wikipedia EN · Computer".to_string();
    }
    if lower.contains("geography") {
        return "Wikipedia EN · Geography".to_string();
    }
    if lower.contains("history") {
        return "Wikipedia EN · History".to_string();
    }
    if lower.contains("mathematics") {
        return "Wikipedia EN · Mathematics".to_string();
    }
    if lower.contains("medicine") {
        return "Wikipedia EN · Medicine".to_string();
    }
    if lower.contains("sociology") {
        return "Wikipedia EN · Sociology".to_string();
    }
    filename.trim_end_matches(".zim").to_string()
}

// ============================================================================
// LEITOR ZIM 6.x LAZY (ABRE ARQUIVOS DE 6+ GB EM < 2 ms COM BUSCA BINÁRIA O(log N))
// ============================================================================

#[derive(Debug, Clone)]
struct ZimHeader {
    major_version: u16,
    minor_version: u16,
    article_count: u32,
    cluster_count: u32,
    url_ptr_pos: u64,
    title_ptr_pos: u64,
    cluster_ptr_pos: u64,
    mime_list_pos: u64,
}

#[derive(Debug, Clone)]
enum DirentPayload {
    Content {
        cluster_number: u32,
        blob_number: u32,
    },
    Redirect {
        redirect_index: u32,
    },
    Other,
}

#[derive(Debug, Clone)]
struct ZimDirent {
    mime_type: u16,
    namespace: char,
    payload: DirentPayload,
    url: String,
    title: String,
}

impl ZimDirent {
    fn display_title(&self) -> &str {
        if self.title.trim().is_empty() {
            &self.url
        } else {
            &self.title
        }
    }
}

struct LazyZimReader {
    file: File,
    header: ZimHeader,
    mime_types: Vec<String>,
}

impl LazyZimReader {
    fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("Falha ao abrir arquivo ZIM {}: {e}", path.display()))?;
        let header = parse_zim_header(&mut file)?;
        let mime_types = parse_mime_types(&mut file, &header)?;

        Ok(Self {
            file,
            header,
            mime_types,
        })
    }

    fn read_url_ptr(&mut self, index: u32) -> Result<u64, String> {
        if index >= self.header.article_count {
            return Err(format!("Índice de artigo fora dos limites: {index}"));
        }
        let pos = self.header.url_ptr_pos + (index as u64) * 8;
        self.file
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Erro seek url_ptr[{index}]: {e}"))?;
        let mut buf = [0u8; 8];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("Erro leitura url_ptr[{index}]: {e}"))?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_title_ptr(&mut self, title_pos_index: u32) -> Result<u32, String> {
        if self.header.title_ptr_pos == 0 || self.header.title_ptr_pos == u64::MAX {
            return Err("Índice title_ptr_pos v0 ausente neste arquivo ZIM.".to_string());
        }
        if title_pos_index >= self.header.article_count {
            return Err(format!(
                "Índice de título fora dos limites: {title_pos_index}"
            ));
        }
        let pos = self
            .header
            .title_ptr_pos
            .checked_add((title_pos_index as u64) * 4)
            .ok_or_else(|| "Overflow ao calcular posição de title_ptr.".to_string())?;
        self.file
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Erro seek title_ptr[{title_pos_index}]: {e}"))?;
        let mut buf = [0u8; 4];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("Erro leitura title_ptr[{title_pos_index}]: {e}"))?;
        Ok(u32::from_le_bytes(buf))
    }

    fn read_dirent_at_index(&mut self, article_index: u32) -> Result<ZimDirent, String> {
        let offset = self.read_url_ptr(article_index)?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Erro seek dirent offset {offset}: {e}"))?;

        let mut reader = BufReader::with_capacity(256, &mut self.file);
        let mut fixed = [0u8; 8];
        reader
            .read_exact(&mut fixed)
            .map_err(|e| format!("Erro lendo cabeçalho dirent: {e}"))?;

        let mime_type = u16::from_le_bytes([fixed[0], fixed[1]]);
        let _extra_len = fixed[2];
        let namespace = fixed[3] as char;

        let payload = match mime_type {
            REDIRECT_MIME_TYPE => {
                let mut buf = [0u8; 4];
                reader
                    .read_exact(&mut buf)
                    .map_err(|e| format!("Erro lendo redirect_index: {e}"))?;
                DirentPayload::Redirect {
                    redirect_index: u32::from_le_bytes(buf),
                }
            }
            LINK_TARGET_MIME_TYPE | DELETED_MIME_TYPE => DirentPayload::Other,
            _ => {
                let mut buf = [0u8; 8];
                reader
                    .read_exact(&mut buf)
                    .map_err(|e| format!("Erro lendo cluster/blob: {e}"))?;
                DirentPayload::Content {
                    cluster_number: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
                    blob_number: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
                }
            }
        };

        let url = read_c_string(&mut reader)?;
        let title = read_c_string(&mut reader)?;

        Ok(ZimDirent {
            mime_type,
            namespace,
            payload,
            url,
            title,
        })
    }

    fn resolve_dirent(&mut self, mut idx: u32) -> Result<(u32, ZimDirent), String> {
        let mut hops = 0usize;
        loop {
            let d = self.read_dirent_at_index(idx)?;
            match d.payload {
                DirentPayload::Redirect { redirect_index } => {
                    hops += 1;
                    if hops > 32 {
                        return Err("Loop de redirecionamento no arquivo ZIM.".to_string());
                    }
                    idx = redirect_index;
                }
                _ => return Ok((idx, d)),
            }
        }
    }

    fn mime_name(&self, mime_idx: u16) -> &str {
        self.mime_types
            .get(mime_idx as usize)
            .map(String::as_str)
            .unwrap_or("application/octet-stream")
    }

    fn lower_bound_by_ns_url(&mut self, target_ns: char, target_url: &str) -> Result<u32, String> {
        let mut lo: u32 = 0;
        let mut hi: u32 = self.header.article_count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let d = self.read_dirent_at_index(mid)?;
            let ord = d
                .namespace
                .cmp(&target_ns)
                .then_with(|| d.url.as_str().cmp(target_url));
            if ord.is_lt() {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        Ok(lo)
    }

    fn find_exact_by_ns_url(
        &mut self,
        ns: char,
        url: &str,
    ) -> Result<Option<(u32, ZimDirent)>, String> {
        let idx = self.lower_bound_by_ns_url(ns, url)?;
        if idx >= self.header.article_count {
            return Ok(None);
        }
        let d = self.read_dirent_at_index(idx)?;
        if d.namespace == ns && d.url == url {
            Ok(Some((idx, d)))
        } else {
            Ok(None)
        }
    }

    fn get_metadata_str(&mut self, key: &str) -> Option<String> {
        let (idx, _) = self.find_exact_by_ns_url('M', key).ok()??;
        let (_, resolved) = self.resolve_dirent(idx).ok()?;
        let bytes = self.read_content_bytes(&resolved).ok()?;
        let mut s = String::from_utf8_lossy(&bytes).into_owned();
        while s.ends_with('\0') {
            s.pop();
        }
        let trimmed = s.trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    fn read_cluster_ptr(&mut self, cluster_number: u32) -> Result<u64, String> {
        if cluster_number >= self.header.cluster_count {
            return Err(format!("Cluster fora dos limites: {cluster_number}"));
        }
        let pos = self.header.cluster_ptr_pos + (cluster_number as u64) * 8;
        self.file
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Erro seek cluster_ptr[{cluster_number}]: {e}"))?;
        let mut buf = [0u8; 8];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("Erro leitura cluster_ptr[{cluster_number}]: {e}"))?;
        Ok(u64::from_le_bytes(buf))
    }

    fn read_content_bytes(&mut self, dirent: &ZimDirent) -> Result<Vec<u8>, String> {
        let (cluster_number, blob_number) = match dirent.payload {
            DirentPayload::Content {
                cluster_number,
                blob_number,
            } => (cluster_number, blob_number as usize),
            _ => return Err("Entrada ZIM não contém conteúdo direto.".to_string()),
        };

        let offset = self.read_cluster_ptr(cluster_number)?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Erro seek cluster {cluster_number}: {e}"))?;

        let mut info = [0u8; 1];
        self.file
            .read_exact(&mut info)
            .map_err(|e| format!("Erro lendo byte de info do cluster: {e}"))?;

        let compression = info[0] & 0x0f;
        let extended = (info[0] & 0x10) != 0;
        let offset_width: usize = if extended { 8 } else { 4 };

        match compression {
            0 | 1 => {
                let first_off = read_offset_u64(&mut self.file, offset_width)?;
                let n_blobs = (first_off as usize)
                    .checked_div(offset_width)
                    .and_then(|v| v.checked_sub(1))
                    .ok_or_else(|| "Tabela de offsets de cluster inválida.".to_string())?;
                if blob_number >= n_blobs {
                    return Err(format!("Blob {blob_number} fora dos limites ({n_blobs})."));
                }
                self.file
                    .seek(SeekFrom::Start(
                        offset + 1 + (blob_number as u64) * (offset_width as u64),
                    ))
                    .map_err(|e| format!("Erro seek offset blob: {e}"))?;
                let start = read_offset_u64(&mut self.file, offset_width)?;
                let end = read_offset_u64(&mut self.file, offset_width)?;
                if end < start {
                    return Err("Intervalo de blob inválido no cluster.".to_string());
                }
                let len = (end - start) as usize;
                self.file
                    .seek(SeekFrom::Start(offset + 1 + start))
                    .map_err(|e| format!("Erro seek corpo blob: {e}"))?;
                let mut out = vec![0u8; len];
                self.file
                    .read_exact(&mut out)
                    .map_err(|e| format!("Erro lendo corpo do blob: {e}"))?;
                Ok(out)
            }
            5 => {
                let mut decoder = zstd::stream::read::Decoder::new(&mut self.file)
                    .map_err(|e| format!("Erro inicializando decodificador ZSTD: {e}"))?
                    .single_frame();
                let mut raw = Vec::new();
                decoder
                    .read_to_end(&mut raw)
                    .map_err(|e| format!("Erro descompactando cluster ZSTD: {e}"))?;
                extract_blob_from_decompressed_cluster(&raw, blob_number, offset_width)
            }
            other => Err(format!(
                "Compressão de cluster ZIM não suportada (código {other}; suportado: sem compressão e ZSTD)."
            )),
        }
    }

    fn search_by_title_prefix(&mut self, prefix: &str, max_hits: usize) -> Vec<u32> {
        let prefix_lower = prefix.to_lowercase();
        let mut hits = Vec::new();
        if prefix_lower.is_empty() || max_hits == 0 {
            return hits;
        }

        let total = self.header.article_count;
        if total == 0 {
            return hits;
        }

        let mut variants = Vec::new();
        variants.push(prefix.to_string());
        let capitalized = capitalize_first(prefix);
        if !variants.contains(&capitalized) {
            variants.push(capitalized);
        }
        let lower = prefix.to_lowercase();
        if !variants.contains(&lower) {
            variants.push(lower);
        }

        let mut seen = HashSet::new();

        for ns in ['C', 'A'] {
            for variant in &variants {
                if hits.len() >= max_hits {
                    break;
                }
                let url_variant = variant.replace(' ', "_");
                if let Ok(start_idx) = self.lower_bound_by_ns_url(ns, &url_variant) {
                    let mut idx = start_idx;
                    let mut scanned = 0;
                    while idx < total && scanned < 48 && hits.len() < max_hits {
                        let Ok(d) = self.read_dirent_at_index(idx) else {
                            break;
                        };
                        if d.namespace != ns {
                            break;
                        }
                        let url_l = d.url.to_lowercase().replace('_', " ");
                        let title_l = d.display_title().to_lowercase();
                        if !url_l.starts_with(&prefix_lower) && !title_l.starts_with(&prefix_lower) {
                            break;
                        }
                        if seen.insert(idx) {
                            hits.push(idx);
                        }
                        idx += 1;
                        scanned += 1;
                    }
                }
            }
        }

        if hits.len() < max_hits
            && self.header.title_ptr_pos > 0
            && self.header.title_ptr_pos != u64::MAX
        {
            for variant in &variants {
                if hits.len() >= max_hits {
                    break;
                }
                let mut lo: u32 = 0;
                let mut hi: u32 = total;
                while lo < hi {
                    let mid = lo + (hi - lo) / 2;
                    let Ok(art_idx) = self.read_title_ptr(mid) else {
                        break;
                    };
                    let Ok(d) = self.read_dirent_at_index(art_idx) else {
                        break;
                    };
                    if d.display_title() < variant.as_str() {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }

                let mut pos = lo;
                let mut scanned = 0;
                while pos < total && scanned < 64 && hits.len() < max_hits {
                    let Ok(art_idx) = self.read_title_ptr(pos) else {
                        break;
                    };
                    let Ok(d) = self.read_dirent_at_index(art_idx) else {
                        break;
                    };
                    let title_l = d.display_title().to_lowercase();
                    if !title_l.starts_with(&prefix_lower) {
                        if scanned > 12 {
                            break;
                        }
                    } else if (d.namespace == 'C' || d.namespace == 'A') && seen.insert(art_idx) {
                        hits.push(art_idx);
                    }
                    pos += 1;
                    scanned += 1;
                }
            }
        }

        if hits.len() < max_hits {
            let tokens: Vec<String> = prefix_lower
                .split_whitespace()
                .filter(|w| w.chars().count() >= 3)
                .map(str::to_string)
                .collect();
            if let Some(first_tok) = tokens.first() {
                let first_cap = capitalize_first(first_tok);
                for ns in ['C', 'A'] {
                    if hits.len() >= max_hits {
                        break;
                    }
                    if let Ok(start_idx) = self.lower_bound_by_ns_url(ns, &first_cap) {
                        let mut idx = start_idx;
                        let mut scanned = 0;
                        while idx < total && scanned < 120 && hits.len() < max_hits {
                            let Ok(d) = self.read_dirent_at_index(idx) else {
                                break;
                            };
                            if d.namespace != ns {
                                break;
                            }
                            let hay = format!(
                                "{} {}",
                                d.display_title().to_lowercase(),
                                d.url.to_lowercase().replace('_', " ")
                            );
                            if !hay.contains(first_tok.as_str()) {
                                break;
                            }
                            if tokens.iter().all(|t| hay.contains(t.as_str())) && seen.insert(idx) {
                                hits.push(idx);
                            }
                            idx += 1;
                            scanned += 1;
                        }
                    }
                }
            }
        }

        hits
    }

    /// Busca múltiplos termos candidatos (ex: termos PT + cognatos EN) usando busca binária O(log N),
    /// retornando pares `(url, titulo)` únicos prontos para o parser de artigos (sem descompactar clusters).
    fn search_candidate_urls_fast(
        &mut self,
        terms: &[String],
        max_urls: usize,
    ) -> Vec<(String, String)> {
        let mut results = Vec::new();
        let mut seen_urls = HashSet::new();

        for term in terms {
            if results.len() >= max_urls {
                break;
            }
            let raw = self.search_by_title_prefix(term, (max_urls - results.len()).min(8) * 2);
            for idx in raw {
                if results.len() >= max_urls {
                    break;
                }
                let Ok((_, resolved)) = self.resolve_dirent(idx) else {
                    continue;
                };
                if resolved.namespace != 'C' && resolved.namespace != 'A' {
                    continue;
                }
                let mime = self.mime_name(resolved.mime_type);
                if !mime.starts_with("text/html") && !mime.starts_with("text/plain") {
                    continue;
                }
                // Evita páginas de desambiguação ou listas vazias se já temos bons candidatos
                let title = resolved.display_title().to_string();
                if title.trim().is_empty() {
                    continue;
                }
                if seen_urls.insert(resolved.url.clone()) {
                    results.push((resolved.url, title));
                }
            }
        }
        results
    }
}

// ============================================================================
// ETAPA 2: PARSER HTML DE ARTIGOS WIKIPEDIA COM `scraper`
// Remove infobox, navbox, referências e tabelas grandes; divide por h2/h3 em chunks ~250–300 palavras.
// ============================================================================

fn is_noisy_class(class_attr: &str) -> bool {
    const EXACT_NOISY_TOKENS: &[&str] = &[
        "infobox",
        "infobox_v2",
        "navbox",
        "vertical-navbox",
        "ambox",
        "mbox-small",
        "sistersitebox",
        "metadata",
        "mw-editsection",
        "reference",
        "reflist",
        "mw-references-wrap",
        "references",
        "hatnote",
        "shortdescription",
        "toc",
        "thumb",
        "noprint",
        "mw-empty-elt",
        "catlinks",
        "portal",
        "sidebar",
        "mw-jump-link",
        "mw-indicators",
        "magnify",
        "gallery",
    ];
    for tok in class_attr.split_whitespace() {
        let t = tok.to_ascii_lowercase();
        if EXACT_NOISY_TOKENS.contains(&t.as_str())
            || t.starts_with("infobox")
            || t.starts_with("navbox")
            || t.starts_with("ambox")
            || t.starts_with("mbox-")
        {
            return true;
        }
    }
    false
}

fn is_noisy_id(id_attr: &str) -> bool {
    let lower = id_attr.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "toc" | "catlinks" | "mw-navigation" | "sitesub" | "contentsub" | "jump-to-nav"
    )
}

fn is_trailing_boilerplate_heading(heading: &str) -> bool {
    let clean = heading.trim().to_ascii_lowercase();
    matches!(
        clean.as_str(),
        "references"
            | "external links"
            | "see also"
            | "further reading"
            | "notes"
            | "notes and references"
            | "bibliography"
            | "sources"
            | "citations"
            | "referências"
            | "referencias"
            | "notas"
            | "notas e referências"
            | "notas e referencias"
            | "ver também"
            | "ver tambem"
            | "ligações externas"
            | "ligacoes externas"
            | "bibliografia"
            | "leitura adicional"
            | "fontes"
    )
}

fn is_large_table(node: NodeRef<Node>) -> bool {
    let mut rows = 0usize;
    let mut cells = 0usize;
    let mut stack = vec![node];
    while let Some(cur) = stack.pop() {
        if let Node::Element(el) = cur.value() {
            let name = el.name();
            if name.eq_ignore_ascii_case("tr") {
                rows += 1;
            } else if name.eq_ignore_ascii_case("td") || name.eq_ignore_ascii_case("th") {
                cells += 1;
            }
            if rows > 4 || cells > 12 {
                return true;
            }
        }
        for child in cur.children() {
            stack.push(child);
        }
    }
    false
}

fn extract_node_plain_text(node: NodeRef<Node>) -> String {
    let mut buf = String::new();
    let mut stack = vec![node];
    while let Some(cur) = stack.pop() {
        match cur.value() {
            Node::Text(t) => {
                buf.push_str(&t);
            }
            Node::Element(el) => {
                let name = el.name();
                if name.eq_ignore_ascii_case("script")
                    || name.eq_ignore_ascii_case("style")
                    || name.eq_ignore_ascii_case("sup")
                {
                    continue;
                }
                if let Some(cls) = el.attr("class") {
                    if is_noisy_class(cls) {
                        continue;
                    }
                }
                // Empilha em ordem reversa para preservar a ordem natural de leitura
                let children: Vec<_> = cur.children().collect();
                for ch in children.into_iter().rev() {
                    stack.push(ch);
                }
            }
            _ => {
                let children: Vec<_> = cur.children().collect();
                for ch in children.into_iter().rev() {
                    stack.push(ch);
                }
            }
        }
    }
    clean_extracted_text(&buf)
}

struct DomWalkState {
    sections: Vec<ArticleSection>,
    current_h2: Option<String>,
    current_title: String,
    current_buf: String,
    stopped: bool,
}

impl DomWalkState {
    fn new() -> Self {
        Self {
            sections: Vec::new(),
            current_h2: None,
            current_title: "Introdução".to_string(),
            current_buf: String::new(),
            stopped: false,
        }
    }

    fn flush_section(&mut self) {
        let cleaned = clean_section_paragraphs(&self.current_buf);
        self.current_buf.clear();
        if !cleaned.is_empty() {
            self.sections.push(ArticleSection {
                titulo: self.current_title.clone(),
                texto: cleaned,
            });
        }
    }

    fn walk(&mut self, node: NodeRef<Node>) {
        if self.stopped {
            return;
        }
        match node.value() {
            Node::Text(t) => {
                self.current_buf.push_str(&t);
            }
            Node::Element(el) => {
                let tag = el.name().to_ascii_lowercase();
                if tag == "html" || tag == "body" {
                    for child in node.children() {
                        if self.stopped {
                            break;
                        }
                        self.walk(child);
                    }
                    return;
                }
                if matches!(
                    tag.as_str(),
                    "head"
                        | "title"
                        | "script"
                        | "style"
                        | "noscript"
                        | "svg"
                        | "math"
                        | "figure"
                        | "audio"
                        | "video"
                        | "nav"
                        | "footer"
                        | "header"
                        | "aside"
                        | "button"
                        | "input"
                        | "select"
                        | "form"
                        | "h1"
                ) {
                    return;
                }

                if let Some(id) = el.attr("id") {
                    if is_noisy_id(id) {
                        return;
                    }
                }
                if let Some(cls) = el.attr("class") {
                    if is_noisy_class(cls) {
                        return;
                    }
                }
                if tag == "sup" {
                    // Remove marcadores de nota/citação `[1]`
                    let txt = extract_node_plain_text(node);
                    if txt.starts_with('[') || txt.chars().all(|c| c.is_ascii_digit()) {
                        return;
                    }
                }
                if tag == "table" && is_large_table(node) {
                    return;
                }

                if tag == "h2" {
                    let heading = extract_node_plain_text(node);
                    if is_trailing_boilerplate_heading(&heading) {
                        self.flush_section();
                        self.stopped = true;
                        return;
                    }
                    if !heading.is_empty() {
                        self.flush_section();
                        self.current_h2 = Some(heading.clone());
                        self.current_title = heading;
                    }
                    return;
                }

                if tag == "h3" {
                    let heading = extract_node_plain_text(node);
                    if is_trailing_boilerplate_heading(&heading) {
                        return;
                    }
                    if !heading.is_empty() {
                        self.flush_section();
                        self.current_title = match &self.current_h2 {
                            Some(h2) if !h2.is_empty() => format!("{h2} › {heading}"),
                            _ => heading,
                        };
                    }
                    return;
                }

                if tag == "br" {
                    self.current_buf.push('\n');
                    return;
                }

                let is_block = matches!(
                    tag.as_str(),
                    "p" | "li" | "dd" | "dt" | "blockquote" | "div" | "tr" | "section" | "article"
                );
                if is_block && !self.current_buf.ends_with('\n') {
                    self.current_buf.push('\n');
                }

                for child in node.children() {
                    if self.stopped {
                        break;
                    }
                    self.walk(child);
                }

                if is_block && !self.current_buf.ends_with('\n') {
                    self.current_buf.push('\n');
                }
            }
            _ => {
                for child in node.children() {
                    if self.stopped {
                        break;
                    }
                    self.walk(child);
                }
            }
        }
    }
}

fn clean_extracted_text(raw: &str) -> String {
    static RE_CIT: OnceLock<Regex> = OnceLock::new();
    static RE_WS: OnceLock<Regex> = OnceLock::new();

    let re_cit = RE_CIT.get_or_init(|| {
        Regex::new(r"(?i)\[\s*(?:\d+(?:\s*[,–-]\s*\d+)*|edit|editar|citation needed|carece de fontes)\s*\]")
            .unwrap()
    });
    let re_ws = RE_WS.get_or_init(|| Regex::new(r"[ \t\r\n]+").unwrap());

    let no_cit = re_cit.replace_all(raw, "");
    re_ws.replace_all(&no_cit, " ").trim().to_string()
}

fn clean_section_paragraphs(raw: &str) -> String {
    let mut paragraphs = Vec::new();
    for line in raw.lines() {
        let cleaned = clean_extracted_text(line);
        if cleaned.len() >= 2 {
            paragraphs.push(cleaned);
        }
    }
    paragraphs.join("\n\n")
}

/// Divide as seções limpas de um artigo em pedaços de ~250 a 300 palavras, preservando `{base, titulo, secao, url, texto}`.
fn chunk_sections(
    base: &str,
    titulo: &str,
    url: &str,
    secoes: &[ArticleSection],
) -> Vec<ArticleChunk> {
    let mut chunks = Vec::new();

    for sec in secoes {
        let words_total = sec.texto.split_whitespace().count();
        if words_total == 0 {
            continue;
        }
        if words_total <= CHUNK_MAX_WORDS {
            chunks.push(ArticleChunk {
                base: base.to_string(),
                titulo: titulo.to_string(),
                secao: sec.titulo.clone(),
                url: url.to_string(),
                texto: sec.texto.clone(),
            });
            continue;
        }

        // Quebra por parágrafos (e por frases se um parágrafo passar de 300 palavras)
        let mut current = String::new();
        let mut current_words = 0usize;

        let flush = |chunks: &mut Vec<ArticleChunk>, current: &mut String, current_words: &mut usize| {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                chunks.push(ArticleChunk {
                    base: base.to_string(),
                    titulo: titulo.to_string(),
                    secao: sec.titulo.clone(),
                    url: url.to_string(),
                    texto: trimmed.to_string(),
                });
            }
            current.clear();
            *current_words = 0;
        };

        for para in sec.texto.split("\n\n") {
            let p_trimmed = para.trim();
            if p_trimmed.is_empty() {
                continue;
            }
            let p_words = p_trimmed.split_whitespace().count();
            if current_words > 0 && current_words + p_words > CHUNK_MAX_WORDS {
                flush(&mut chunks, &mut current, &mut current_words);
            }

            if p_words <= CHUNK_MAX_WORDS {
                if !current.is_empty() {
                    current.push_str("\n\n");
                }
                current.push_str(p_trimmed);
                current_words += p_words;
                if current_words >= CHUNK_TARGET_WORDS {
                    flush(&mut chunks, &mut current, &mut current_words);
                }
            } else {
                // Parágrafo muito longo: fatia por palavras em janelas de CHUNK_TARGET_WORDS
                let words: Vec<&str> = p_trimmed.split_whitespace().collect();
                for slice in words.chunks(CHUNK_TARGET_WORDS) {
                    if current_words > 0 && current_words + slice.len() > CHUNK_MAX_WORDS {
                        flush(&mut chunks, &mut current, &mut current_words);
                    }
                    if !current.is_empty() {
                        current.push(' ');
                    }
                    current.push_str(&slice.join(" "));
                    current_words += slice.len();
                    if current_words >= CHUNK_TARGET_WORDS {
                        flush(&mut chunks, &mut current, &mut current_words);
                    }
                }
            }
        }
        flush(&mut chunks, &mut current, &mut current_words);
    }

    chunks
}

pub fn parse_article_html(
    html: &str,
    base: &str,
    titulo: &str,
    url: &str,
) -> (Vec<ArticleSection>, Vec<ArticleChunk>) {
    let doc = Html::parse_document(html);
    let mut state = DomWalkState::new();
    state.walk(*doc.root_element());
    state.flush_section();

    let chunks = chunk_sections(base, titulo, url, &state.sections);
    (state.sections, chunks)
}

// ============================================================================
// UTILITÁRIOS DE CABEÇALHO ZIM
// ============================================================================

fn parse_zim_header(file: &mut File) -> Result<ZimHeader, String> {
    file.seek(SeekFrom::Start(0))
        .map_err(|e| format!("Erro seek cabeçalho ZIM: {e}"))?;
    let mut buf = [0u8; ZIM_HEADER_SIZE];
    file.read_exact(&mut buf)
        .map_err(|e| format!("Erro lendo cabeçalho ZIM (80 bytes): {e}"))?;

    let magic = u32::from_le_bytes(buf[0..4].try_into().unwrap());
    if magic != ZIM_MAGIC_NUMBER {
        return Err(format!(
            "Arquivo ZIM inválido (magic esperado 0x{ZIM_MAGIC_NUMBER:08x}, obtido 0x{magic:08x})."
        ));
    }

    Ok(ZimHeader {
        major_version: u16::from_le_bytes(buf[4..6].try_into().unwrap()),
        minor_version: u16::from_le_bytes(buf[6..8].try_into().unwrap()),
        article_count: u32::from_le_bytes(buf[24..28].try_into().unwrap()),
        cluster_count: u32::from_le_bytes(buf[28..32].try_into().unwrap()),
        url_ptr_pos: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        title_ptr_pos: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
        cluster_ptr_pos: u64::from_le_bytes(buf[48..56].try_into().unwrap()),
        mime_list_pos: u64::from_le_bytes(buf[56..64].try_into().unwrap()),
    })
}

fn parse_mime_types(file: &mut File, header: &ZimHeader) -> Result<Vec<String>, String> {
    let mut end_pos = header.url_ptr_pos.min(header.cluster_ptr_pos);
    if header.title_ptr_pos > header.mime_list_pos {
        end_pos = end_pos.min(header.title_ptr_pos);
    }
    if end_pos <= header.mime_list_pos {
        return Err("Posição da lista de MIME types inválida no ZIM.".to_string());
    }
    let size = (end_pos - header.mime_list_pos).min(65536) as usize;
    file.seek(SeekFrom::Start(header.mime_list_pos))
        .map_err(|e| format!("Erro seek mime_list: {e}"))?;
    let mut buf = vec![0u8; size];
    file.read_exact(&mut buf)
        .map_err(|e| format!("Erro lendo mime_list: {e}"))?;

    let mut mimes = Vec::new();
    let mut pos = 0usize;
    while pos < buf.len() {
        if buf[pos] == 0 {
            break;
        }
        if let Some(rel_end) = buf[pos..].iter().position(|&b| b == 0) {
            mimes.push(String::from_utf8_lossy(&buf[pos..pos + rel_end]).into_owned());
            pos += rel_end + 1;
        } else {
            break;
        }
    }
    Ok(mimes)
}

fn read_offset_u64(reader: &mut impl Read, width: usize) -> Result<u64, String> {
    if width == 8 {
        let mut b = [0u8; 8];
        reader
            .read_exact(&mut b)
            .map_err(|e| format!("Erro lendo offset u64: {e}"))?;
        Ok(u64::from_le_bytes(b))
    } else {
        let mut b = [0u8; 4];
        reader
            .read_exact(&mut b)
            .map_err(|e| format!("Erro lendo offset u32: {e}"))?;
        Ok(u32::from_le_bytes(b) as u64)
    }
}

fn extract_blob_from_decompressed_cluster(
    raw: &[u8],
    blob_number: usize,
    offset_width: usize,
) -> Result<Vec<u8>, String> {
    let read_at = |idx: usize| -> Result<usize, String> {
        let pos = idx * offset_width;
        if pos + offset_width > raw.len() {
            return Err("Offset de blob fora do buffer descompactado.".to_string());
        }
        if offset_width == 8 {
            Ok(u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap()) as usize)
        } else {
            Ok(u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize)
        }
    };

    let start = read_at(blob_number)?;
    let end = read_at(blob_number + 1)?;
    if end < start || end > raw.len() {
        return Err(format!(
            "Fatia de blob inválida ({start}..{end} de {} bytes).",
            raw.len()
        ));
    }
    Ok(raw[start..end].to_vec())
}

fn read_c_string(reader: &mut impl Read) -> Result<String, String> {
    let mut bytes = Vec::with_capacity(64);
    let mut b = [0u8; 1];
    loop {
        reader
            .read_exact(&mut b)
            .map_err(|e| format!("Erro lendo string NUL no dirent ZIM: {e}"))?;
        if b[0] == 0 {
            break;
        }
        bytes.push(b[0]);
        if bytes.len() > 8192 {
            break;
        }
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn capitalize_first(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

pub fn html_to_plain_text(html: &str) -> String {
    let (secoes, _) = parse_article_html(html, "", "", "");
    secoes
        .into_iter()
        .map(|s| s.texto)
        .collect::<Vec<_>>()
        .join("\n\n")
}

// ============================================================================
// API PÚBLICA DO MÓDULO DE CONHECIMENTO (.ZIM, ZERO PORTA HTTP)
// ============================================================================

// Cache das bibliotecas `.zim` descobertas (evita reabrir e descompactar metadados a cada consulta)
static ZIM_LIBS_CACHE: OnceLock<Mutex<Option<(PathBuf, Vec<ZimLibraryInfo>)>>> = OnceLock::new();

pub fn list_zim_libraries(paths: &AppPaths) -> Result<Vec<ZimLibraryInfo>, String> {
    let dir = paths.knowledge_dir();
    if !dir.is_dir() {
        return Ok(Vec::new());
    }

    let cache = ZIM_LIBS_CACHE.get_or_init(|| Mutex::new(None));
    if let Ok(guard) = cache.lock() {
        if let Some((ref cached_dir, ref libs)) = *guard {
            if *cached_dir == dir {
                return Ok(libs.clone());
            }
        }
    }

    let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
        .map_err(|e| format!("Falha ao listar {}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("zim"))
                    .unwrap_or(false)
        })
        .collect();

    entries.sort();

    let mut libs = Vec::new();
    for path in entries {
        let filename = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let size_mb = ((size_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0;

        if let Ok(mut zim) = LazyZimReader::open(&path) {
            let title = zim.get_metadata_str("Title");
            let language = zim.get_metadata_str("Language");
            let date = zim.get_metadata_str("Date");
            let description = zim.get_metadata_str("Description");
            libs.push(ZimLibraryInfo {
                filename,
                path: path.to_string_lossy().into_owned(),
                size_mb,
                major_version: zim.header.major_version,
                minor_version: zim.header.minor_version,
                article_count: zim.header.article_count,
                cluster_count: zim.header.cluster_count,
                title,
                language,
                date,
                description,
            });
        }
    }
    if let Ok(mut guard) = cache.lock() {
        *guard = Some((dir, libs.clone()));
    }
    Ok(libs)
}

fn resolve_target_zim(
    paths: &AppPaths,
    zim_file: Option<&str>,
) -> Result<(String, PathBuf), String> {
    let dir = paths.knowledge_dir();
    if let Some(raw) = zim_file.map(str::trim).filter(|s| !s.is_empty()) {
        let safe = sanitize_filename(raw)?;
        let candidate = dir.join(&safe);
        if candidate.is_file() {
            return Ok((safe, candidate));
        }
        return Err(format!(
            "Biblioteca ZIM não encontrada: {}",
            candidate.display()
        ));
    }

    let libs = list_zim_libraries(paths)?;
    if libs.is_empty() {
        return Err(format!(
            "Nenhum arquivo .zim encontrado em {}.",
            dir.display()
        ));
    }
    if let Some(pt) = libs
        .iter()
        .find(|l| l.filename.to_ascii_lowercase().contains("wikipedia_pt"))
    {
        return Ok((pt.filename.clone(), PathBuf::from(&pt.path)));
    }
    Ok((libs[0].filename.clone(), PathBuf::from(&libs[0].path)))
}

pub fn search_knowledge_zim(
    paths: &AppPaths,
    query: &str,
    zim_file: Option<&str>,
    limit: Option<usize>,
) -> Result<KnowledgeSearchResponse, String> {
    let clean_query = query.trim();
    if clean_query.is_empty() {
        return Err("Consulta de busca vazia.".to_string());
    }
    let max_results = limit.unwrap_or(10).clamp(1, 50);
    let started = Instant::now();

    let (zim_name, zim_path) = resolve_target_zim(paths, zim_file)?;
    let mut zim = LazyZimReader::open(&zim_path)?;

    let raw_indices = zim.search_by_title_prefix(clean_query, max_results * 2);
    let mut results = Vec::new();
    let mut seen_urls = HashSet::new();

    for idx in raw_indices {
        if results.len() >= max_results {
            break;
        }
        let Ok((_, resolved)) = zim.resolve_dirent(idx) else {
            continue;
        };
        if resolved.namespace != 'C' && resolved.namespace != 'A' {
            continue;
        }
        let mime = zim.mime_name(resolved.mime_type).to_string();
        if !mime.starts_with("text/html") && !mime.starts_with("text/plain") {
            continue;
        }
        if !seen_urls.insert(resolved.url.clone()) {
            continue;
        }

        let snippet = zim
            .read_content_bytes(&resolved)
            .ok()
            .map(|bytes| {
                let raw_text = String::from_utf8_lossy(&bytes);
                let plain = html_to_plain_text(&raw_text);
                plain.chars().take(240).collect::<String>()
            })
            .unwrap_or_default();

        results.push(KnowledgeSearchHit {
            zim_file: zim_name.clone(),
            title: resolved.display_title().to_string(),
            url: resolved.url,
            namespace: resolved.namespace.to_string(),
            mime_type: mime,
            snippet,
        });
    }

    Ok(KnowledgeSearchResponse {
        query: clean_query.to_string(),
        zim_file: zim_name,
        elapsed_ms: started.elapsed().as_millis() as u64,
        total_returned: results.len(),
        results,
    })
}

/// Etapa 2: `ler_artigo(base, caminho)` -> devolve `{base, titulo, url, secoes[], chunks[], content}`,
/// com remoção de infobox/navbox/referências/tabelas grandes e cache LRU em memória.
pub fn read_knowledge_article_zim(
    paths: &AppPaths,
    zim_file: &str,
    url: &str,
    max_chars: Option<usize>,
) -> Result<KnowledgeArticle, String> {
    let started = Instant::now();
    let (zim_name, zim_path) = resolve_target_zim(paths, Some(zim_file))?;
    let clean_url = url.trim().trim_start_matches('/').to_string();

    let cache_key = (zim_name.clone(), clean_url.clone());
    if let Ok(mut cache) = article_cache().lock() {
        if let Some(cached) = cache.get(&cache_key) {
            let mut hit = cached.clone();
            hit.from_cache = true;
            hit.elapsed_ms = started.elapsed().as_millis() as u64;
            return Ok(apply_max_chars(hit, max_chars));
        }
    }

    let mut zim = LazyZimReader::open(&zim_path)?;
    let found = zim
        .find_exact_by_ns_url('C', &clean_url)?
        .or(zim.find_exact_by_ns_url('A', &clean_url)?)
        .ok_or_else(|| format!("Artigo '{clean_url}' não encontrado em {zim_name}."))?;

    let (_, resolved) = zim.resolve_dirent(found.0)?;
    let mime = zim.mime_name(resolved.mime_type).to_string();
    let title = resolved.display_title().to_string();
    let resolved_url = resolved.url.clone();
    let bytes = zim.read_content_bytes(&resolved)?;
    let raw_str = String::from_utf8_lossy(&bytes);

    let (secoes, chunks) = if mime.contains("html") {
        parse_article_html(&raw_str, &zim_name, &title, &resolved_url)
    } else {
        let plain = raw_str.trim().to_string();
        let secs = if plain.is_empty() {
            Vec::new()
        } else {
            vec![ArticleSection {
                titulo: "Introdução".to_string(),
                texto: plain,
            }]
        };
        let ch = chunk_sections(&zim_name, &title, &resolved_url, &secs);
        (secs, ch)
    };

    let full_content = secoes
        .iter()
        .map(|s| format!("## {}\n{}", s.titulo, s.texto))
        .collect::<Vec<_>>()
        .join("\n\n");

    let article = KnowledgeArticle {
        base: zim_name.clone(),
        zim_file: zim_name,
        titulo: title.clone(),
        title,
        url: resolved_url,
        mime_type: mime,
        secoes,
        chunks,
        content: full_content,
        truncated: false,
        from_cache: false,
        elapsed_ms: started.elapsed().as_millis() as u64,
    };

    if let Ok(mut cache) = article_cache().lock() {
        cache.put(cache_key, article.clone());
    }

    Ok(apply_max_chars(article, max_chars))
}

fn apply_max_chars(mut article: KnowledgeArticle, max_chars: Option<usize>) -> KnowledgeArticle {
    let Some(limit) = max_chars else {
        return article;
    };
    let safe_limit = limit.clamp(500, 100_000);
    if article.content.chars().count() > safe_limit {
        article.content = article.content.chars().take(safe_limit).collect();
        article.truncated = true;
    }
    article
}

/// Busca em paralelo em TODAS as bases `.zim` disponíveis e devolve até `max_articles` candidatos
/// `(zim_filename, url, title)` já parseados em `ArticleChunk` (usando o cache LRU).
pub fn collect_candidate_chunks_parallel(
    paths: &AppPaths,
    terms_pt: &[String],
    terms_en: &[String],
    max_articles: usize,
) -> Result<(Vec<ArticleChunk>, usize), String> {
    let libs = list_zim_libraries(paths)?;
    if libs.is_empty() {
        return Ok((Vec::new(), 0));
    }

    let cap = max_articles.clamp(1, MAX_CANDIDATE_ARTICLES_PER_QUERY);
    let per_lib_cap = ((cap / libs.len().max(1)) + 3).clamp(3, 8);

    // Fase 1: busca binária O(log N) em paralelo em todas as bases `.zim`
    let mut candidate_refs: Vec<(String, String, String)> = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for lib in &libs {
            let zim_path = PathBuf::from(&lib.path);
            let filename = lib.filename.clone();
            let is_pt = filename.to_ascii_lowercase().contains("_pt_");
            let search_terms: Vec<String> = if is_pt {
                let mut t = terms_pt.to_vec();
                for en in terms_en {
                    if !t.iter().any(|x| x.eq_ignore_ascii_case(en)) {
                        t.push(en.clone());
                    }
                }
                t
            } else {
                let mut t = terms_en.to_vec();
                for pt in terms_pt {
                    if !t.iter().any(|x| x.eq_ignore_ascii_case(pt)) {
                        t.push(pt.clone());
                    }
                }
                t
            };

            handles.push(s.spawn(move || -> Vec<(String, String, String)> {
                let Ok(mut reader) = LazyZimReader::open(&zim_path) else {
                    return Vec::new();
                };
                reader
                    .search_candidate_urls_fast(&search_terms, per_lib_cap)
                    .into_iter()
                    .map(|(url, title)| (filename.clone(), url, title))
                    .collect()
            }));
        }

        // Intercala resultados de cada base em round-robin para garantir diversidade entre PT e EN
        let per_lib_lists: Vec<Vec<(String, String, String)>> = handles
            .into_iter()
            .filter_map(|h| h.join().ok())
            .collect();
        let max_len = per_lib_lists.iter().map(|v| v.len()).max().unwrap_or(0);
        for rank in 0..max_len {
            for list in &per_lib_lists {
                if candidate_refs.len() >= cap {
                    break;
                }
                if let Some(item) = list.get(rank) {
                    candidate_refs.push(item.clone());
                }
            }
            if candidate_refs.len() >= cap {
                break;
            }
        }
    });

    let articles_count = candidate_refs.len();
    if articles_count == 0 {
        return Ok((Vec::new(), 0));
    }

    // Fase 2: parse paralelo dos 20–30 artigos candidatos usando o cache LRU
    let mut all_chunks = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (zim_name, url, _title) in &candidate_refs {
            let p_clone = paths.clone();
            let z_clone = zim_name.clone();
            let u_clone = url.clone();
            handles.push(s.spawn(move || {
                read_knowledge_article_zim(&p_clone, &z_clone, &u_clone, None).ok()
            }));
        }
        for h in handles {
            if let Ok(Some(art)) = h.join() {
                all_chunks.extend(art.chunks);
            }
        }
    });

    Ok((all_chunks, articles_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_wikipedia_html_strips_noise_and_splits_sections() {
        let sample = r#"
        <html><body>
          <h1>Fotossíntese</h1>
          <table class="infobox"><tr><td>Dados da infobox</td></tr></table>
          <div class="hatnote">Ver também outra página</div>
          <p>A fotossíntese é o processo biológico que converte luz solar em energia química.<sup class="reference">[1]</sup></p>
          <h2>Mecanismo<span class="mw-editsection">[editar]</span></h2>
          <p>Ocorre nos cloroplastos das células vegetais.</p>
          <h3>Fase clara</h3>
          <p>Absorve fótons através da clorofila.</p>
          <h2>Referências</h2>
          <ol class="references"><li>Referência bibliográfica que não deve entrar.</li></ol>
          <table class="navbox"><tr><td>Rodapé navbox</td></tr></table>
        </body></html>
        "#;

        let (secoes, chunks) =
            parse_article_html(sample, "wikipedia_pt.zim", "Fotossíntese", "Fotossíntese");
        assert_eq!(secoes.len(), 3);
        assert_eq!(secoes[0].titulo, "Introdução");
        assert!(secoes[0].texto.contains("energia química"));
        assert!(!secoes[0].texto.contains("Dados da infobox"));
        assert!(!secoes[0].texto.contains("[1]"));
        assert_eq!(secoes[1].titulo, "Mecanismo");
        assert_eq!(secoes[2].titulo, "Mecanismo › Fase clara");
        assert!(secoes.iter().all(|s| !s.texto.contains("Referência bibliográfica")));
        assert!(secoes.iter().all(|s| !s.texto.contains("Rodapé navbox")));
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[2].secao, "Mecanismo › Fase clara");
    }

    #[test]
    fn opens_local_zim_returns_10_results_and_reads_article() {
        let Ok(paths) = AppPaths::resolve() else {
            return;
        };
        let libs = list_zim_libraries(&paths).expect("Listagem de .zim deve funcionar");
        if libs.is_empty() {
            return;
        }

        let search = search_knowledge_zim(&paths, "Brasil", None, Some(10))
            .expect("Busca no .zim padrão deve funcionar");
        assert_eq!(search.results.len(), 10);

        let first = &search.results[0];
        let article = read_knowledge_article_zim(&paths, &first.zim_file, &first.url, None)
            .expect("Leitura e parse de artigo .zim deve funcionar");
        println!(
            "[ETAPA 2] Artigo '{}' ({}) -> {} seções, {} chunks em {}ms (cache={})",
            article.titulo,
            article.base,
            article.secoes.len(),
            article.chunks.len(),
            article.elapsed_ms,
            article.from_cache
        );
        for sec in article.secoes.iter().take(6) {
            println!("  - Seção: {} ({} palavras)", sec.titulo, sec.texto.split_whitespace().count());
        }
        assert!(article.secoes.len() >= 2, "Artigo deve ter múltiplas seções h2/h3");
        assert!(!article.chunks.is_empty());
        assert!(!article.from_cache);

        // Segunda leitura deve vir instantaneamente do cache LRU
        let cached = read_knowledge_article_zim(&paths, &first.zim_file, &first.url, None)
            .expect("Segunda leitura deve vir do cache LRU");
        assert!(cached.from_cache);
        assert!(cached.elapsed_ms < 50);

        // Valida também o crate `libzim-rs` em buffer ZIM
        let mut synthetic = vec![0u8; ZIM_HEADER_SIZE];
        synthetic[0..4].copy_from_slice(&ZIM_MAGIC_NUMBER.to_le_bytes());
        synthetic[56..64].copy_from_slice(&80u64.to_le_bytes());
        synthetic[32..40].copy_from_slice(&100u64.to_le_bytes());
        synthetic[48..56].copy_from_slice(&120u64.to_le_bytes());
        synthetic.extend_from_slice(b"text/html\0");
        synthetic.resize(120, 0);
        let parsed = libzim_rs::ZimFile::parse_bytes(std::io::Cursor::new(synthetic))
            .expect("libzim-rs deve fazer parse válido de cabeçalho ZIM");
        assert_eq!(parsed.header.magic_number, ZIM_MAGIC_NUMBER);
    }
}
