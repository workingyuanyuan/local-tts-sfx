# local-tts：Agent 專案規則

本機 TTS 與音效服務，讓 coding agent 用本機 GPU 生成旁白與音效。安裝、使用、架構圖、API 與錯誤碼見 [README.md](README.md)。這份文件只寫修改本 repo 時必須遵守、而且測試不一定擋得住的規則；其餘行為以程式與 `tests/` 為準，改某個模組前先讀它的檔頭說明與對應的測試。

## 專案擁有者的決定（要改先問）

- 預設語音模型是 `fish-drama3`（依據見 `docs/drama3-report.md`）。它的授權是 Fish Audio Community License（商用有限制），README 與 NOTICE 要保留 "Built with Fish Audio" 與授權說明。
- 時長門檻（`engine.py`）：
  - 漏唸：輸出為空，或估計超過 2 秒、且生成時長低於「估計 × 0.3 − 0.5 秒」。重試，最終報錯。
  - 疑似漏句：估計超過 2 秒、且低於「估計 × 0.7」（沒有寬限）。重試；仍偏短時保留最長的一次，並在 `warnings` 註明。
  - 持續發聲：高於「估計 × 2.2 + 3 秒」。重試，最終報錯。
- 句中少幾個字的漏唸是模型問題，**不要**在服務端加 ASR 或其他防護。
- `models.yaml` 的取樣參數是官方或上游的預設，沒有實測依據不要改。Drama 3 的 `text_chunk_size` 刻意設得很大，讓切段、重試與時長檢查都由本服務負責。
- 批次生成（`batch_size`）在 repo 預設為 1，由各機器以 `LOCAL_TTS_BATCH_SIZE` 開啟（依據見 `docs/batch-bench-report.md`）；`compile` 預設開啟，各機器以 `LOCAL_TTS_SFX_COMPILE` 覆寫。

## 不可破壞的契約

**排程與子程序**
- 一個服務程序、同一時間一個 GPU 執行者：同程序內的語音 adapter、Drama 3 的 audio.cpp 伺服器子程序，或音效 worker 子程序，三者不同時載入。
- 佇列與保留的結果都有上限：佇列滿回 `queue_full`；尚未過期的完成音訊超過 `max_result_bytes` 回 `results_full`（取回後音訊仍保留到過期，可重複取回）。
- 切換模型前先卸載目前的模型。閒置卸載與手動卸載只在沒有執行中工作、且佇列為空時進行，並持有排程器的鎖。
- 子程序要結束並回收（reap）才算釋放顯存；卸載失敗時該模型仍是目前模型，在它釋放前不載入其他模型。
- 子程序死掉、逾時或回應無效時：終止並回收，該工作以明確錯誤失敗，之後可以再載入。對子程序的每次讀寫都有期限與大小上限。
- 只送 audio.cpp 已知的選項：它會靜默接受未知的鍵。

**API**
- 不支援的參數與標記一律明確報錯，絕不靜默忽略（HTTP 與 MCP 都一樣）；未知的模型或聲音回錯並列出可用項目。
- OpenAI 相容範圍只有 `/v1/audio/speech` 的 `model`、`input`、`voice`、`response_format`；其他擴充欄位要寫進 README。
- 未指定 `voice` 時不使用任何已註冊的聲音。預設以第一個至少 3 秒的合格片段作為同一次呼叫（含 `clips`）後續片段的參考，在它之前較短的片段用這個參考重新生成。指定 `voice` 時，每一段都用同一個參考音檔。
- 使用者註冊的聲音放在 repo 外（`config.user_voices_dir()`），不寫入 `config/voices.yaml`。
- 服務不開啟也不寫入呼叫端的檔案：註冊聲音時由 tts-mcp／CLI 讀檔上傳，音訊由它們寫到呼叫端指定的**絕對路徑**，目標已存在時預設報錯。
- tts-mcp 與 CLI 送出時一律帶 `Idempotency-Key`（伺服器端是選用）。工作建立後，每個錯誤都要帶 `job_id` 與接續方式；永遠不要自動建立第二個生成工作，回應遺失時只能用同一個 key 重送。
- 一次呼叫的等待請求（送出、輪詢、健康查詢）共用同一個期限；完成音訊的下載與本機寫檔不在此限。

**音效**
- 只有非同步（`POST /v1/sfx/jobs`），不加同步端點；工作的基礎設施和語音共用。
- 不做任何語音專用的處理：不切句、不依時長重試、不去除靜音、沒有聲音參考與 `[pause]`。每段生成一次；單段錯誤只讓該段失敗。
- 等待預估以「每段的生成時間」計，與語音的 RTF 分開記錄。
- 沒有 worker 環境、權重或 GPU 時給明確錯誤，不能讓服務崩潰；沒有 C 編譯器時改為不編譯執行並在 `warnings` 註明，不是錯誤。

## 模型與相依套件

單元測試用假 adapter，下面這些改壞了測試也不會失敗。

- MOSS-TTS：**不要改 `n_vq_for_inference`**。注意力用 SDPA，照官方設定關閉 cuDNN SDPA（`enable_cudnn_sdp(False)`），flash、mem_efficient、math 保持開啟；不裝 flash-attn。`codec_weight_dtype` 必須明確設定（HF 上的程式碼預設是 bf16，GitHub 上的是 fp32）。
- 版本一律固定：HF revision、權重的 sha256 與 audio.cpp 發行檔寫在 `config/models.yaml`；MOSS-TTS 是固定 commit 的 submodule（`third_party/MOSS-TTS`）。權重不放進 repo。
- 三個環境各自由 `uv.lock` 鎖定：repo 根目錄、`workers/fish-drama3`（只有 nvidia-*-cu12 wheels）、`workers/moss-sfx`。改相依用 `uv lock`，安裝用 `uv sync --frozen`，兩個 worker 環境加 `--project <目錄>`；Drama 3 的安裝一律用 `scripts/install_fish_drama3.sh`。
- 音效 `worker.py` 不 import `local_tts`，服務程序也不 import `moss_soundeffect_v2`。不要用 `torchaudio.save`／`pipe.save_audio`（torchcodec 載入失敗）：worker 回傳 float32 樣本，由服務的 `audio.py` 編碼。

## 可攜性

- 程式、設定、腳本、規則與文件中不寫死任何本機路徑、使用者名稱或硬體（GPU 型號、顯存大小）。路徑由檔案自身位置推導、用 `$PWD`，或由安裝腳本代入 `{{LOCAL_TTS_ROOT}}`；需要的資源寫在 README 的需求段落。
- 支援 Linux x86_64（原生或 WSL2）加 NVIDIA GPU。只在特定環境才有的功能（`wslpath`、systemd、GPU），在其他環境要給明確的錯誤，不能直接崩潰。

## 開發與測試

- 用 uv 管理的 Python 3.12 venv，執行時用 `.venv/bin/python`，不要動系統 Python。
- 單元測試：`.venv/bin/python -m pytest -q tests`（不需 GPU）。修 bug 時要補回歸測試。計時相關的斷言要計算請求次數，或留足寬鬆的上限。
- 使用 GPU 的實測腳本（`scripts/*_run.sh`，產物在不進 repo 的 `outputs/`）執行前先讀腳本檔頭與 README 的「測試」：`step1_run.sh` 與 `sfx_run.sh` 自己載入模型，要先停止服務或卸載它的模型，以免搶顯存；`step2_run.sh` 會停止並重新啟動 systemd 服務；其餘需要服務正在執行。
- 改了 `config/server.yaml`、`config/models.yaml`、伺服器程式或 `workers/moss-sfx/worker.py` 後，要重啟服務（`systemctl --user restart local-tts`）才會生效；聲音檔修改後會自動重新讀取。
- 改了 `agent-rules/` 後要重新執行 `scripts/install_agent_rules.sh`。規則以 skill 安裝，不把內容寫進 `~/.codex/AGENTS.md`（那會載入每個專案的上下文）。
- 結束程序要用確切的 PID，**不要用 `pkill -f`**：它可能比對到自己的 shell。

## 文件

- README 用繁體中文撰寫，內容要和程式一致：CLI 參數、MCP 工具、HTTP 端點、錯誤碼與設定。
- `docs/` 是各步當時的實測與審查紀錄，不改寫其中的結果；新的實測或審查另寫一份新的報告。
