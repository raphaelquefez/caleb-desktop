use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone)]
pub struct AppPaths {
    pub root: PathBuf,
    pub caleb_exe: PathBuf,
    pub models_dir: PathBuf,
    pub profiles_dir: PathBuf,
}

impl AppPaths {
    pub fn resolve() -> Result<Self, String> {
        let root = find_workspace_root().ok_or_else(|| {
            "Não foi possível localizar CALEB.exe no diretório de trabalho nem nos diretórios pais."
                .to_string()
        })?;

        let caleb_exe = root.join("CALEB.exe");

        let local_models = root.join("Modelos");
        let models_dir = if local_models.exists() {
            local_models
        } else {
            let fallback = root
                .parent()
                .map(|p| p.join("CALEB").join("Motor_Caleb").join("Modelos"));
            match fallback {
                Some(path) if path.exists() => path,
                _ => local_models,
            }
        };

        let profiles_dir = root.join("Perfis_Kcpps");
        if !profiles_dir.exists() {
            std::fs::create_dir_all(&profiles_dir).map_err(|e| {
                format!(
                    "Falha ao criar diretório Perfis_Kcpps em {}: {e}",
                    profiles_dir.display()
                )
            })?;
        }

        Ok(Self {
            root,
            caleb_exe,
            models_dir,
            profiles_dir,
        })
    }

    pub fn model_cli_path(&self, filename: &str) -> String {
        let safe = sanitize_filename(filename).unwrap_or_default();
        let local_candidate = self.root.join("Modelos").join(&safe);
        if local_candidate.exists() || self.models_dir == self.root.join("Modelos") {
            format!("./Modelos/{safe}")
        } else {
            self.models_dir.join(&safe).to_string_lossy().into_owned()
        }
    }

    pub fn profile_cli_path(&self, filename: &str) -> String {
        let safe = ensure_kcpps_extension(&sanitize_filename(filename).unwrap_or_default());
        format!("./Perfis_Kcpps/{safe}")
    }

    pub fn motor_python_dir(&self) -> PathBuf {
        let local = self.root.join("motor_python");
        if local.exists() {
            return local;
        }
        if let Some(fallback) = self
            .root
            .parent()
            .map(|p| p.join("CALEB").join("motor_python"))
        {
            if fallback.exists() {
                return fallback;
            }
        }
        local
    }

    /// Diretório local contendo `kokoro-v1.0.fp16.onnx` (ou `kokoro-v1.0.onnx`), `voices-v1.0.bin`, `espeak-ng.dll` e `espeak-ng-data`.
    pub fn kokoro_dir(&self) -> PathBuf {
        let models_kokoro = self.models_dir.join("kokoro_tts");
        if models_kokoro.join("kokoro-v1.0.fp16.onnx").is_file()
            || models_kokoro.join("kokoro-v1.0.onnx").is_file()
        {
            return models_kokoro;
        }
        self.motor_python_dir()
    }

    /// Resolve o arquivo ONNX do Kokoro dando prioridade ao modelo FP16 (`kokoro-v1.0.fp16.onnx`).
    #[allow(dead_code)]
    pub fn kokoro_model_path(&self) -> PathBuf {
        self.kokoro_model_path_for("fp16")
    }

    /// Resolve o arquivo ONNX do Kokoro conforme a precisão escolhida (`"fp16"` ou `"fp32"`),
    /// com fallback automático caso apenas um dos arquivos esteja presente em disco.
    pub fn kokoro_model_path_for(&self, precision: &str) -> PathBuf {
        let dir = self.kokoro_dir();
        let fp16 = dir.join("kokoro-v1.0.fp16.onnx");
        let fp32 = dir.join("kokoro-v1.0.onnx");
        if precision.trim().eq_ignore_ascii_case("fp32") {
            if fp32.is_file() {
                return fp32;
            }
            if fp16.is_file() {
                return fp16;
            }
            return fp32;
        }
        if fp16.is_file() {
            return fp16;
        }
        fp32
    }

    /// Subpasta local do projeto onde os modelos GGML Q8_0 (INT8) do Whisper (`small`, `medium`, `large-v3-turbo`) ficam salvos.
    pub fn whisper_ggml_dir(&self) -> PathBuf {
        self.models_dir.join("whisper_ggml")
    }

    /// Diretório local contendo as DLLs nativas do `whisper.cpp` (`whisper.dll`, `ggml.dll`, `ggml-cuda.dll`, `ggml-cpu-*.dll`).
    pub fn whisper_runtime_dir(&self) -> PathBuf {
        let local = self.motor_python_dir().join("whisper_runtime");
        if local.join("whisper.dll").is_file() {
            return local;
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                let beside_exe = dir.join("whisper_runtime");
                if beside_exe.join("whisper.dll").is_file() {
                    return beside_exe;
                }
                if dir.join("whisper.dll").is_file() {
                    return dir.to_path_buf();
                }
            }
        }
        local
    }

    pub fn voice_config_path(&self) -> PathBuf {
        self.root.join("voice_config.json")
    }

    /// Diretório contendo as bibliotecas offline `.zim` (ex: `BANCO_DADOS_WIKIPEDIA`).
    pub fn knowledge_dir(&self) -> PathBuf {
        let local = self.root.join("BANCO_DADOS_WIKIPEDIA");
        if local.is_dir() {
            return local;
        }
        let local_conhecimento = self.root.join("Conhecimento");
        if local_conhecimento.is_dir() {
            return local_conhecimento;
        }
        if let Some(parent_wiki) = self.root.parent().map(|p| p.join("BANCO_DADOS_WIKIPEDIA")) {
            if parent_wiki.is_dir() {
                return parent_wiki;
            }
        }
        local
    }

    /// Diretório contendo o cross-encoder ONNX multilíngue (`model_O2.onnx` + `tokenizer.json`).
    pub fn reranker_dir(&self) -> PathBuf {
        let candidates = [
            self.root.join("Motor_Organização").join("Reranker"),
            self.models_dir.join("Reranker"),
            self.models_dir.join("reranker_onnx"),
        ];
        for c in candidates {
            if c.join("tokenizer.json").is_file() {
                return c;
            }
        }
        if let Some(parent_reranker) = self
            .root
            .parent()
            .map(|p| p.join("CALEB").join("Motor_Organização").join("Reranker"))
        {
            if parent_reranker.join("tokenizer.json").is_file() {
                return parent_reranker;
            }
        }
        self.models_dir.join("Reranker")
    }
}

fn find_workspace_root() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.to_path_buf());
        }
    }

    for start in candidates {
        let mut current: Option<&Path> = Some(start.as_path());
        while let Some(dir) = current {
            if dir.join("CALEB.exe").is_file() {
                return Some(dir.to_path_buf());
            }
            current = dir.parent();
        }
    }
    None
}

pub fn sanitize_filename(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Nome de arquivo vazio.".to_string());
    }
    if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains(':') {
        return Err(format!("Nome de arquivo inválido (caminho não permitido): {trimmed}"));
    }
    let path = Path::new(trimmed);
    let mut comps = path.components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(os_str)), None) => {
            let s = os_str.to_string_lossy().trim().to_string();
            if s.is_empty() || s == "." || s == ".." {
                Err(format!("Nome de arquivo inválido: {trimmed}"))
            } else {
                Ok(s)
            }
        }
        _ => Err(format!("Nome de arquivo inválido: {trimmed}")),
    }
}

pub fn extract_basename(raw: &str) -> String {
    let normalized = raw.trim().replace('\\', "/");
    normalized
        .rsplit('/')
        .next()
        .unwrap_or("")
        .trim()
        .to_string()
}

pub fn ensure_kcpps_extension(name: &str) -> String {
    let trimmed = name.trim();
    if trimmed.to_ascii_lowercase().ends_with(".kcpps") {
        trimmed.to_string()
    } else {
        format!("{trimmed}.kcpps")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_local_whisper_ggml_subdirectory() {
        let tmp = std::env::temp_dir().join(format!("caleb_test_paths_{}", std::process::id()));
        let paths = AppPaths {
            root: tmp.clone(),
            caleb_exe: tmp.join("CALEB.exe"),
            models_dir: tmp.join("Modelos"),
            profiles_dir: tmp.join("Perfis_Kcpps"),
        };
        assert_eq!(paths.whisper_ggml_dir(), tmp.join("Modelos").join("whisper_ggml"));
        assert_eq!(
            paths.whisper_runtime_dir(),
            tmp.join("motor_python").join("whisper_runtime")
        );
    }
}
