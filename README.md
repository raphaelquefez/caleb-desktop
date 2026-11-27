# C.A.L.E.B. Desktop

Aplicativo desktop nativo para Windows construído em **Tauri v2 (Rust + React/TypeScript)** para orquestrar modelos de linguagem locais (GGUF via **KoboldCpp**), voz offline (**whisper.cpp** STT e **Kokoro** TTS) e consulta a enciclopédias offline (**Kiwix `.zim`** com reranking ONNX em CPU). O projeto centraliza governança de hardware, controle de VRAM, chat com streaming e um assistente flutuante de ditado/edição global por atalhos Win32 — tudo 100% local, sem chaves de API externas.

---

## Principais funcionalidades

- **Governança de modelos GGUF (`CALEB.exe` / KoboldCpp):**
  - Inicialização e encerramento limpo do servidor local (`127.0.0.1:5001`) com **Windows Job Objects** (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) para evitar processos órfãos segurando VRAM.
  - Suporte a modo único e **Router Mode** (`--routermode --admin`), CRUD de perfis `.kcpps`, prévia de argumentos CLI e visualizador de logs em memória (últimas 150 linhas).
  - Ajuste fino de hardware e contexto: backend (`Vulkan`, `CUDA`, `CPU`), camadas na GPU (`--gpulayers`), threads/BLAS, batch/ubatch, `--autofit`, quantização de KV cache (`f16`, `bf16`, `q8_0`, `q5_1`, `q4_0`), Flash Attention, Smart Cache, Jinja/Thinking e suporte a projetor multimodal (`mmproj`) para modelos de visão.
- **Telemetria de GPU e contexto:**
  - Leitura periódica via `nvidia-smi` (VRAM total/usada/livre, utilização e temperatura da GPU, além da VRAM alocada pelo processo `CALEB.exe`) e barra de uso do contexto (KV). O polling pausa automaticamente quando a janela principal está minimizada ou oculta.
- **Chat local com streaming e raciocínio estruturado:**
  - Streaming SSE direto em `/v1/chat/completions`, separação visual em tempo real de blocos `<think>` / `reasoning_content`, ditado direto por microfone e reprodução da resposta por voz (Kokoro TTS).
- **Conhecimento offline (`.zim` + RAG sem servidor HTTP extra):**
  - Leitor nativo em Rust para arquivos **Kiwix ZIM v6.x** (descompressão `zstd` e busca binária `O(log N)` sem carregar índices inteiros na RAM), limpeza HTML e fatiamento por seções `h2`/`h3` com cache LRU (256 artigos).
  - Reranking multilíngue via cross-encoder ONNX (`mMiniLMv2`) executado **100% em CPU (`0% VRAM`)**, com injeção transitória (~1500 tokens) por turno sem poluir o histórico da conversa e modal visualizador das fontes citadas.
- **Voz local e Mascote flutuante Hangai:**
  - Janela flutuante transparente sempre no topo (`228×162`, Canvas 60fps com detecção de clique por máscara de opacidade) e ícone na **System Tray**.
  - Atalhos globais Win32 configuráveis (ex.: `F9`/`F10`, `Ctrl+Shift+X`/`D`) para **ditado global** (transcreve via `whisper.cpp` nativo e injeta texto na janela ativa) e **edição assistida por IA** (copia o texto selecionado, envia instrução falada ao LLM local com *system prompt* editável e substitui o trecho).
  - Síntese de voz em português (**Kokoro-82M ONNX**) com fonemização nativa via `espeak-ng` (FFI).

---

## Tecnologias usadas

- **Backend / Desktop:** Tauri v2, Rust (Edition 2021), `tokio`, `reqwest`, `serde` / `serde_json`, `cpal` (captura de áudio), `ort` (ONNX Runtime dinâmico com CUDA/CPU), `libloading` (FFI), `zstd`, `scraper`, `lru`, `tokenizers`, `windows-sys` (Win32 API: Job Objects, Hotkeys, Clipboard, SendInput).
- **Frontend:** React 19, TypeScript 5.8, Vite 6, CSS nativo.
- **Motores locais integrados:** KoboldCpp (`CALEB.exe`), `whisper.cpp` (FFI via `whisper.dll` / `ggml-cuda.dll`), Kokoro-82M ONNX + eSpeak NG (FFI via `espeak-ng.dll`), cross-encoder ONNX (`mMiniLMv2`).

---

## Visão geral da arquitetura

```text
+-----------------------------------------------------------------------+
|  Frontend (React 19 + TypeScript + Vite)                              |
|  - Janela principal (`main`): Painel GGUF | Chat (+RAG) | Voz/Hangai  |
|  - Janela flutuante (`mascote`): Canvas 60fps transparente (Hangai)   |
+----------------------------+----------------------+-------------------+
                             | Tauri IPC            | HTTP SSE (Chat)
                             v                      v
+--------------------------------------+    +---------------------------+
|  Backend Nativo Rust (`src-tauri/`)  |    |  CALEB.exe (KoboldCpp)    |
|  - `caleb.rs` + `process_guard.rs`   +--->|  127.0.0.1:5001           |
|  - `vram.rs` (nvidia-smi)            |    |  Modelos GGUF + mmproj    |
|  - `mascote.rs` + `win32_bridge.rs`  |    +---------------------------+
|  - `whisper_stt.rs` (FFI whisper.dll)|
|  - `kokoro_tts.rs` (ORT + espeak-ng) |
|  - `knowledge.rs` + `..._rerank.rs`  |--> Arquivos .zim + Reranker CPU
+--------------------------------------+
```

### Gestão de VRAM

O projeto foi desenhado para operar com conforto em GPUs domésticas com VRAM limitada (ex.: 6 GB):

- **LLM (`CALEB.exe`):** único servidor HTTP local (`:5001`). Controlado por `--gpulayers`, `--quantkv`, `--contextsize`, `--autofit` e opção `--mmprojcpu` (roda o codificador de visão na CPU quando a VRAM está apertada). Ao parar ou fechar o app, o Windows Job Object e a rotina de limpeza (`cleanup_all_caleb_blocking`) garantem liberação imediata da porta e da VRAM.
- **Whisper STT (`whisper.cpp`):** usa modelos GGML quantizados (`small` Q5_1 ~181 MB ou `large-v3-turbo` Q5_0 ~547 MB). Pode operar **sob demanda** (carrega e chama `whisper_free` ao terminar cada transcrição, mantendo 0 MB em repouso) ou **residente** (`whisperKeepLoaded`) para reduzir latência.
- **Kokoro TTS (ONNX):** execução estritamente *one-shot* (`synthesize_kokoro_oneshot`), com suporte a FP16/FP32 e fallback automático `CUDA → CPU`. A sessão ONNX é liberada (`drop(session)`) logo após gerar o áudio, mantendo **0 MB de VRAM em repouso**.
- **RAG offline `.zim` + Reranker:** o leitor `.zim` opera sob demanda com cache LRU em RAM e o cross-encoder ONNX roda fixado em **CPU (`0% VRAM`)**, sem competir com o LLM na placa de vídeo.

---

## Requisitos

- **Sistema operacional:** Windows 10 ou Windows 11 (64 bits).
- **Hardware:**
  - GPU NVIDIA com drivers atualizados e `nvidia-smi` no `PATH` (recomendado para aceleração CUDA em LLM/Whisper/Kokoro e telemetria de VRAM; mínimo sugerido: 6 GB de VRAM para modelos 4B quantizados). Também suporta **Vulkan** ou **CPU** no KoboldCpp e **CPU** no Whisper/Kokoro.
  - 8 GB+ de RAM (16 GB recomendado ao combinar LLM + RAG offline).
- **Ferramentas de build (para compilar/rodar em modo dev):**
  - [Node.js](https://nodejs.org/) 18+ (com `npm`)
  - [Rust](https://www.rust-lang.org/tools/install) (toolchain `msvc` + Cargo)
  - [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) e Microsoft Edge WebView2 Runtime (já presente no Windows 10/11 atualizado).

---

## Como baixar os modelos e arquivos externos

Os binários, DLLs de runtime, modelos de IA e bases `.zim` não ficam versionados no Git por excederem os limites do GitHub. Baixe-os das fontes oficiais e coloque nos caminhos abaixo a partir da raiz do projeto:

| Componente | Fonte oficial | Onde colocar |
| :--- | :--- | :--- |
| **KoboldCpp** (`koboldcpp.exe`) | [LostRuins/koboldcpp (Releases)](https://github.com/LostRuins/koboldcpp/releases) | Renomear para `CALEB.exe` na **raiz do projeto** (`./CALEB.exe`). |
| **Modelos LLM GGUF** (e `mmproj` opcional) | [Hugging Face (GGUF)](https://huggingface.co/models?library=gguf) — ex.: quantizações de [Qwen3-4B](https://huggingface.co/Qwen) ou LiquidAI LFM | `./Modelos/` (ex.: `./Modelos/Qwen3-4B-Instruct-2507-Q5_K_M.gguf`). |
| **Whisper STT — Modelos GGML** | [ggerganov/whisper.cpp (Hugging Face)](https://huggingface.co/ggerganov/whisper.cpp) | **Download automático** pelo app no 1º uso em `./Modelos/whisper_ggml/` (`ggml-small-q5_1.bin` / `ggml-large-v3-turbo-q5_0.bin`). |
| **Whisper STT — Runtime Windows** (`whisper.dll`, `ggml.dll`, `ggml-cuda.dll`, `ggml-cpu-*.dll`, DLLs CUDA 12) | [ggml-org/whisper.cpp (Releases)](https://github.com/ggml-org/whisper.cpp/releases) | `./motor_python/whisper_runtime/` |
| **Kokoro TTS v1.0** (`kokoro-v1.0.fp16.onnx` ou `kokoro-v1.0.onnx` + `voices-v1.0.bin`) | [thewh1teagle/kokoro-onnx (Releases)](https://github.com/thewh1teagle/kokoro-onnx/releases) (baseado em [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)) | `./motor_python/` (ou `./Modelos/kokoro_tts/`). |
| **ONNX Runtime** (`onnxruntime.dll` e providers CUDA/shared) | [microsoft/onnxruntime (Releases)](https://github.com/microsoft/onnxruntime/releases) | `./motor_python/` (ou configurar `ORT_DYLIB_PATH` no `.env`). |
| **eSpeak NG** (`espeak-ng.dll` e pasta `espeak-ng-data/`) | [espeak-ng/espeak-ng (Releases)](https://github.com/espeak-ng/espeak-ng/releases) | `./motor_python/` ou instalar em `C:\Program Files\eSpeak NG`. |
| **Bases offline `.zim`** *(opcional, para RAG)* | [Kiwix Library](https://library.kiwix.org/) | `./BANCO_DADOS_WIKIPEDIA/` (ou `./Conhecimento/`). |
| **Reranker ONNX multilíngue** *(opcional, para RAG)* (`model_O2.onnx` ou `model.onnx` + `tokenizer.json`) | [cross-encoder/mmarco-mMiniLMv2-L12-H384-v1](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) (exportado em ONNX) | `./Modelos/Reranker/` |

---

## Como instalar e rodar

1. **Clone o repositório e instale as dependências do frontend:**
   ```powershell
   git clone <url-do-repositorio>
   cd <pasta-do-repositorio>
   npm install
   ```

2. **Prepare os arquivos externos:**
   - Coloque o executável do KoboldCpp na raiz como `CALEB.exe`.
   - Crie a pasta `Modelos/` e adicione ao menos um arquivo `.gguf`.
   - *(Opcional, para Voz/TTS e RAG)* Adicione os runtimes em `motor_python/` e as bases `.zim` + reranker conforme a tabela acima.
   - *(Opcional)* Copie `.env.example` para `.env` caso queira sobrescrever `ORT_DYLIB_PATH`, `CUDA_PATH` ou `TAURI_DEV_HOST`.

3. **Execute em modo de desenvolvimento:**
   ```powershell
   npm run tauri dev
   ```

4. **Gerar build de produção (Windows):**
   ```powershell
   npm run tauri build
   ```

5. **Executar testes automatizados (opcional):**
   ```powershell
   # Testes unitários do backend Rust
   cd src-tauri
   cargo test

   # Teste unitário do parser de blocos <think> (Node.js)
   node --test tests/thinkParser.test.ts
   ```

---

## Estrutura de pastas

```text
.
├── src/                         # Frontend React 19 + TypeScript
│   ├── components/              # GgufPanel, ChatPanel, AudioHangaiPanel, MascoteWindow, StatusHeader
│   ├── styles/                  # Folhas de estilo (janela principal e mascote)
│   └── utils/                   # Parser <think> e utilitários de áudio
├── src-tauri/                   # Backend nativo Rust / Tauri v2
│   ├── src/                     # Governança KoboldCpp, VRAM, Whisper FFI, Kokoro ONNX, ZIM/RAG, Win32
│   ├── capabilities/            # Permissões Tauri v2
│   └── icons/                   # Ícones da aplicação
├── public/assets/               # Sprites PNG e manifesto de animações do mascote Hangai
├── Perfis_Kcpps/                # Perfis JSON (.kcpps) prontos para o KoboldCpp
├── tests/                       # Teste unitário do parser <think>
├── Documentações/               # Referência CLI do KoboldCpp
├── .env.example                 # Variáveis de ambiente opcionais
├── LICENSE                      # Licença MIT
├── index.html / mascote.html    # Entradas HTML das duas janelas Tauri
├── package.json / vite.config.ts
└── README.md
```

> As pastas/arquivos locais pesados (`CALEB.exe`, `Modelos/`, `motor_python/`, `BANCO_DADOS_WIKIPEDIA/`, `voice_config.json`, `node_modules/`, `dist/`, `src-tauri/target/`) são mantidos fora do controle de versão pelo `.gitignore`.

---

## Status e limitações conhecidas

- **Status:** funcional em desenvolvimento ativo (uso pessoal/portfólio).
- **Exclusivo para Windows:** recursos de processo (`Job Objects`), atalhos globais (`RegisterHotKey`), captura/injeção de texto (`SendInput`/Clipboard) e janela transparente *click-through* dependem da API Win32.
- **Telemetria de VRAM:** requer GPU NVIDIA com `nvidia-smi` disponível; sem ela, o app continua operando em Vulkan/CPU, porém sem exibir métricas da placa.
- **Persistência de histórico:** conversas do Chat e logs do motor (buffer circular de 150 linhas) permanecem apenas em memória RAM e são limpos ao fechar o aplicativo.
- **Pré-requisito de boot:** `AppPaths::resolve()` espera localizar `CALEB.exe` na raiz do projeto (ou diretórios pais) para inicializar os caminhos internos.
- **Nome legado de pasta:** `motor_python/` preserva o nome de uma versão anterior por compatibilidade de caminhos; atualmente não há scripts Python — todo o pipeline de áudio e RAG é nativo em Rust/FFI/ONNX.

---

## Sobre o desenvolvimento

Este projeto foi desenvolvido com assistência de inteligência artificial na **IDE Antigravity**, sob minha direção, arquitetura, especificação de requisitos, testes em hardware real e validação contínua.

---

## Licença

Distribuído sob a licença **MIT**. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.

---

## Autor

**Raphael Alves Rodrigues de Oliveira**
