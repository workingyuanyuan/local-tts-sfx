# local-tts

讓 Claude Code、Codex 等 coding agent 用本機 GPU 自己生成旁白語音與音效的服務。語音模型：[Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3)（預設；GGUF 版 [Jmica/Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF)，由 [audio.cpp](https://github.com/0xShug0/audio.cpp) 執行；見「Fish Audio Drama 3」，商用有限制），以及 [MOSS-TTS-Local-Transformer-v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5)（`moss-tts-local-v1.5`）；音效模型：[MOSS-SoundEffect v2.0](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0)（見「音效」）。

**Built with Fish Audio.**

## 這是什麼？

請 coding agent 做「有旁白的短片」「可以用聽的教材」「簡報配音」這類工作時，它需要一個能把文字變成語音的工具。local-tts 就是這個工具，而且完全在你自己的電腦上執行：

- **Agent 會自己判斷何時使用**：裝好之後，不必在 prompt 裡提到 TTS。任務需要聲音時，Agent 會依安裝的使用規則自行呼叫；只要文字稿的任務則不會觸發。
- **三種使用方式**：
  - MCP 工具 `tts-mcp`：給 Claude Code、Codex 等 Agent 用。
  - 命令列 `tts`。
  - HTTP API：部分相容 OpenAI 的 `/v1/audio/speech`。
- **本機生成**：用自己的 NVIDIA GPU 推論，文字與音訊都不會離開這台電腦，也不需要任何雲端 API 金鑰。
- **適合長篇旁白**：
  - 依句子切段、拼接，支援 `[pause 1.5s]` 停頓標記與聲音克隆。
  - 截斷或疑似漏句時自動重試。
  - 長時間的工作用工作 ID 接續，不會因 Agent 逾時而重複生成。
- **輸出交給後續流程**：直接寫成 wav、flac 或 mp3 檔，放在任務的專案目錄裡，可以接著用 ffmpeg 合成影片。
- **音效**：影片、動畫、遊戲原型或 UI 展示需要非語音的聲音（音效、擬音、環境音、轉場、UI 音）時，Agent 用同一個服務以文字生成，每段最長 30 秒。

```
Agent ──MCP stdio──▶ tts-mcp ─┐
      ──shell──────▶ tts CLI ─┤  HTTP
                              ▼
                    tts-server（常駐服務，單一 GPU worker＋有界佇列）
                      ├─ 語音模型 Drama 3（預設）：audio.cpp 伺服器子程序（workers/fish-drama3，只聽 127.0.0.1）
                      ├─ 語音模型 MOSS-TTS：同一程序內的 adapter
                      └─ 音效模型：獨立環境的 worker 子程序（workers/moss-sfx）
                         同一時間只會載入其中一個
```

修改本 repo 時的規則見 [AGENTS.md](AGENTS.md)。開發過程的實測紀錄：[第 1 步](docs/step1-report.md)、[第 2 步](docs/step2-report.md)、[第 3 步](docs/step3-report.md)、[第 4 步](docs/step4-report.md)、[發布前稽核](docs/final-audit.md)、[Drama 3 接入與比較](docs/drama3-report.md)。

## 需求

| 項目 | 需求 |
|---|---|
| 作業系統 | Linux x86_64（原生或 WSL2）。常駐服務建議使用 systemd，沒有 systemd 時可以前景執行 |
| GPU | NVIDIA GPU，需支援 bf16（Ampere／RTX 30 系列或更新）。建議顯存 16 GB 以上：第 1 步量到短句生成時的峰值 12.3 GiB（PyTorch reserved）；第 2 步長文實測時，整卡取樣最高 14,388 MiB，扣除其他程序推估服務約佔 13.3 GiB。16 GB 的卡沒有實測過 |
| 驅動 | 支援 CUDA 12.8 的 NVIDIA 驅動（Linux 570 以上）；PyTorch 自帶 CUDA runtime，不需另裝 CUDA Toolkit |
| 磁碟 | 權重約 16.5 GiB（放在 `~/.cache/huggingface/`；實測模型 8.5 GiB、codec 8.0 GiB），`.venv` 約 7.3 GiB |
| 工具 | `git`、`ffmpeg`（Ubuntu：`sudo apt-get install ffmpeg`）、[uv](https://docs.astral.sh/uv/) |
| Drama 3（預設語音模型） | 權重約 22.9 GiB（24.6 GB）、執行環境約 1.9 GiB（`workers/fish-drama3/`：CUDA 12 函式庫 1.6 GiB 與 audio.cpp 伺服器 280 MiB）。預設把 40 層 MoE 專家全放在 CPU：顯存約多用 11 GiB，記憶體（RAM）約需 18 GiB 以上（實測伺服器常駐 17.7 GiB）。顯存較大時可用 `LOCAL_TTS_DRAMA3_CPU_EXPERT_LAYERS` 減少放在 CPU 的層數以加速（見「Fish Audio Drama 3」）。不需要 CUDA Toolkit 或 nvcc |
| 音效（選用） | 另需權重約 11 GiB 與 worker 環境 `workers/moss-sfx/.venv` 約 7.5 GiB（本機量測）。C 編譯器（`cc`、`gcc` 或 `clang`，或 `$CC`）為選用：有它時以 torch.compile 加速；沒有時自動改為不編譯執行（較慢），並在 `/health`、`/v1/models` 與每個工作結果的 `warnings` 註明，不會報錯 |

只在 RTX 5090 Laptop（24 GB，WSL2 Ubuntu）上完整實測過。其他 GPU 若符合上述需求應可執行，但效能與顯存用量可能不同。

## 安裝

```bash
git clone --recurse-submodules https://github.com/workingyuanyuan/local-tts.git   # MOSS-TTS 是固定在 934d682 的 submodule
cd local-tts                                 # 可以放在任何位置；以下指令都在專案根目錄執行
UV_HTTP_TIMEOUT=600 uv sync --frozen        # 依 uv.lock 建立 .venv（Python 3.12）
# 下載固定 revision 的權重到 ~/.cache/huggingface/（約 16.5 GiB）
uvx --from huggingface_hub hf download OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5 --revision be7766a6735b98bd793f7c79fb720b4d0f5d13b8
uvx --from huggingface_hub hf download OpenMOSS-Team/MOSS-Audio-Tokenizer-v2 --revision f6e20e543b33d2c252a7ef71bdf8aa71e5ff9169
# 預設語音模型 Drama 3（授權限制見「Fish Audio Drama 3」）：CUDA 12 函式庫（uv sync --frozen --project workers/fish-drama3）、
# 固定版本的 audio.cpp 伺服器（核對 sha256）與權重（約 25 GB，核對 sha256）
scripts/install_fish_drama3.sh --download-weights
scripts/install_service.sh                  # 安裝並啟動 systemd user service（見下節）
mkdir -p ~/.local/bin && ln -sfn "$PWD/.venv/bin/tts" ~/.local/bin/tts   # 選用：讓 tts 可直接執行（~/.local/bin 需在 PATH 中）
claude mcp add -s user local-tts -- "$PWD/.venv/bin/tts-mcp"   # 註冊給 Claude Code
codex mcp add local-tts -- "$PWD/.venv/bin/tts-mcp"            # 註冊給 Codex
scripts/install_agent_rules.sh              # 安裝 Agent 使用規則（見「Agent 使用規則」）
.venv/bin/tts health                        # 確認服務正常
```

音效（選用）：音效模型的套件版本和服務衝突（它固定 numpy 1.26.4、transformers 4.57.1），所以有自己的環境，由 `workers/moss-sfx/uv.lock` 鎖定：

```bash
UV_HTTP_TIMEOUT=600 uv sync --frozen --project workers/moss-sfx      # 建立 workers/moss-sfx/.venv
uvx --from huggingface_hub hf download OpenMOSS-Team/MOSS-SoundEffect-v2.0 --revision e35df4d82fbe87fcd5d14e5d100e349c0c3c076d
systemctl --user restart local-tts                                   # 之後 tts health 的 sfx 區段應顯示 worker_installed: true
```

Drama 3：`scripts/install_fish_drama3.sh` 不加 `--download-weights` 時只檢查權重並印出下載指令；之後執行 `systemctl --user restart local-tts`，`tts health` 的 `runtimes` 區段應顯示 `installed: true`、`weights_cached: true`。沒裝執行環境時，使用 `fish-drama3`（包括未指定 `model` 的請求）在送出時就回 503 `model_not_installed`（附 `install_command`）；缺權重時在載入時回 503 `model_weights_missing`（附 `download_command`），其他模型不受影響。不用 Drama 3 的機器（記憶體不足、或授權不適用）把 `config/models.yaml` 的 `default` 改成 `moss-tts-local-v1.5`，並重啟服務。

沒裝 worker 環境時，音效請求回 503 `sfx_worker_not_installed`（附 `install_command`），語音功能不受影響；缺權重時回 503 `model_weights_missing`（附 `download_command`）。

已 clone 但沒有 submodule 時，補跑 `git submodule update --init third_party/MOSS-TTS`（不需要 MOSS-TTS 自己的 submodule）。只想用其中一種 Agent 時，略過另一個的註冊即可。

套件來源由 `pyproject.toml` 固定：torch/torchaudio 來自 PyTorch cu128 index；torchcodec 用 PyPI 的 CPU 版（cu128 版需要 NVIDIA NPP，而我們只處理音訊）。

## 啟動／停止（systemd user service）

`scripts/install_service.sh` 會把 `deploy/local-tts.service` 中的專案路徑換成目前 checkout 的位置，安裝到 `~/.config/systemd/user/`，設定登入後自動啟動，並以目前的程式（重新）啟動服務。專案路徑不可含空白、`%`、引號或反斜線。

搬移專案目錄後，`.venv` 內的執行檔仍指向舊位置，要依序重做：
1. 重建環境：`rm -rf .venv && uv sync --frozen`。
2. 安裝服務：`scripts/install_service.sh`。
3. 用新路徑重新註冊 MCP：先執行 `claude mcp remove -s user local-tts` 與 `codex mcp remove local-tts`，再照「安裝」一節註冊。
4. 重建 `tts` 連結，並執行 `scripts/install_agent_rules.sh`（規則中含有專案路徑）。

```bash
systemctl --user restart local-tts          # 重啟（改了 config/*.yaml 後需要）
systemctl --user stop local-tts             # 停止
systemctl --user status local-tts
```

- 日誌：`journalctl --user -u local-tts -f`
- 健康檢查：`curl -s localhost:8765/health`（埠可用 `config/server.yaml` 或環境變數 `LOCAL_TTS_PORT` 修改；client 端用 `LOCAL_TTS_URL`）
- 模型延遲載入：第一個請求才載入，約 10–20 秒；閒置 10 分鐘後自動卸載。
- 同一時間只載入一個模型：請求另一個模型時，先卸載目前的模型（音效模型與 Drama 3 是結束並回收子程序）再載入，每次切換要數十秒，所以同一個任務的語音與音效應分批生成，不要交錯，也不要交錯使用兩個語音模型。
- 沒有 systemd 或要除錯時，改為前景執行：`HF_HUB_OFFLINE=1 .venv/bin/tts-server`
- 服務異常結束時自動重啟：第一次等 5 秒，之後每次等更久，最多 2 分鐘（systemd 254 以上；較舊的版本固定 5 秒）。排除原因後想立刻啟動，執行 `systemctl --user restart local-tts`，等待時間也會重新從 5 秒算起。
- user service 預設只在使用者登入期間執行；要開機常駐，執行 `sudo loginctl enable-linger $USER`。WSL 中，服務只在 WSL 執行期間運作。
- 每個工作結束、佇列為空時，把 PyTorch 快取但未使用的顯存還給系統（模型權重仍常駐），方便同機的其他 GPU 工作使用。
- 等待時間的預估：服務記錄每個模型實測的 RTF（生成秒數 ÷ 估計語音秒數；載入後的第一個工作含暖機，不計入）與載入秒數（移動平均；重啟後從 0.75 與 20 秒開始），用來計算排隊與執行中工作的 `estimated_remaining_seconds`。
- 多張 GPU 時，可在 service 檔加入 `Environment=CUDA_VISIBLE_DEVICES=1`，指定要用哪一張。

## CLI：`tts`

```bash
tts say "你好，歡迎收看。" -o /abs/path/hello.wav                  # 等到完成，印出路徑與時長（預設模型 Drama 3，自行判斷語言）
tts say -f script.txt -v demo_zh_female -o /abs/out.mp3           # 從檔案讀（-f - 讀 stdin）
tts say "您来自哪 zuo4 cheng2 shi4？" -m moss-tts-local-v1.5 -l zh -v demo_zh_female -o /abs/moss.wav   # MOSS-TTS：要傳語言
tts say "..." -o /abs/out.wav --no-wait --json                    # 只送出，exit 3 並印出 job_id
tts job <job_id> --wait -o /abs/out.wav                           # 等待並取回
tts clips deck.json -d /abs/audio -v demo_zh_female              # 多片段：每個片段一個檔（<id>.wav）
tts job <job_id> --wait -d /abs/audio                             # 取回多片段工作
tts cancel <job_id>                                               # 取消不再需要的工作
tts jobs                                                          # 服務仍記得的工作（最新的在前）
tts unload                                                        # 立即卸載模型，釋放顯存
tts add-voice NAME /abs/ref.wav --description "..." -l zh -t "錄音裡說的話"   # 註冊聲音（--replace 取代）
tts remove-voice NAME                                             # 移除註冊的聲音
tts models | tts voices [-m MODEL] | tts health
tts sfx "a heavy wooden door slams shut" -s 3 -o /abs/door.wav    # 音效（-s/--seconds 必填，最多 30）
tts sfx-clips effects.json -d /abs/sfx [-s 4]                      # 多段音效：每段一個檔（<id>.wav）
```

- `-o` 必須是絕對路徑；在 WSL 中，Windows 路徑（`C:\...`）會用 `wslpath` 轉換（非 WSL 環境回 `invalid_path`）；副檔名決定格式（.wav／.flac／.mp3）
- 目標已存在時報錯，加 `--overwrite` 才覆寫；未指定 `-o` 時寫到 `~/.local/share/local-tts/output/<timestamp>.wav`
- `--json` 輸出機器可讀結果；錯誤一律以 JSON 印到 stderr；結果有 `warnings`（可能漏句）時，文字模式會印到 stderr
- exit code：0 完成、1 錯誤、2 用法錯誤、3 仍在處理（`--no-wait` 或 `--timeout` 到期，工作會繼續執行）、4 多片段工作已結束但有片段失敗或未寫入（結果說明是哪些，並附 `recovery`：合成失敗的片段要另用 `tts clips` 只送那些片段；未寫入的片段才附 `fetch_command`，目標已存在時會帶 `--overwrite`）
- `tts clips FILE`：FILE（`-` 為 stdin）是 JSON 陣列 `[{"id": "s01", "text": "..."}]`，見「多片段工作」；`-d` 為輸出目錄（絕對路徑；省略時在預設輸出目錄下建立新資料夾）
- 工作送出後的錯誤附 `job_id`、`output_path`（多片段為 `output_dir`）與 `fetch_command`（接續等待用）；工作本身失敗（`job_status: "failed"`）或服務已不認得該工作（`unknown_job`，服務重啟或過期）時改附 `recovery`，需修正後重新送出（`tts say`、`tts clips` 與 `tts job` 皆同）
- `--timeline`（`say`、`job`）：結果另附每段的時間軸（見 MCP 的 `timeline`）；`fetch_command` 會保留這個選項
- `tts cancel`：排隊中的工作立即取消（印出 `cancelled`）；執行中的工作在正在生成的那一段（或那一批）完成時停止（印出 `cancelling`）
- `tts jobs`：列出服務仍記得的工作（完成後約保留 1 小時）：id、狀態、錯誤碼、聲音與文字開頭，用來找回遺失的 `job_id`
- `tts unload`：沒有工作在執行或排隊時立即卸載模型；否則回 `model_busy`（附執行中的工作、佇列長度與預估閒置秒數）。下一個請求會重新載入
- `tts add-voice` / `tts remove-voice`：見「設定」的註冊聲音。`-t/--transcript` 是錄音逐字稿（`fish-drama3` 需要；沒給時跳過它，並印出跳過的模型與原因）
- 等待工作時以 long poll 查詢狀態（工作完成或進度改變時立即回應），不再每秒輪詢
- `tts sfx PROMPT -s N`：一段音效。`tts sfx-clips FILE`：FILE（`-` 為 stdin）是 JSON 陣列 `[{"id": "door", "prompt": "...", "seconds": 3, "seed": 1}]`（`seconds`、`seed` 可省略；沒有 `seconds` 的片段用 `-s`，沒有 `seed` 的片段用 `--seed` 加上片段序號，都沒有時由服務隨機產生並在結果中回報）。兩者都接受 `-m/--model`、`--seed`、`--format`、`--steps`、`--cfg-scale`、`--overwrite`、`--no-wait`、`--timeout`、`--json`，exit code、`fetch_command` 與錯誤處理同 `tts say`／`tts clips`；取回同樣用 `tts job <id> --wait -o FILE`（或 `-d DIR`）。`tts jobs`、`tts cancel`、`tts models`、`tts unload`、`tts health` 也涵蓋音效工作與模型
- 環境變數：`LOCAL_TTS_URL`（服務位址）、`LOCAL_TTS_OUTPUT_DIR`（預設輸出目錄）

## MCP：`tts-mcp`

stdio MCP server（`.venv/bin/tts-mcp`）。工具：

| 工具 | 說明 |
|---|---|
| `generate_speech` | `text`、`output_path`（絕對路徑）、`language`、`voice`、`model`、`format`、`overwrite`、`seed`、`timeline`、`wait_seconds`。完成時回傳 path、duration_seconds、sample_rate、channels、format、model、voice、segments；有段落偏短（可能漏句）時另附 `warnings`（含該段文字）；`timeline=true` 時另附 `timeline` |
| `get_speech_job` | 等待 `pending` 的工作並寫檔；重複呼叫回傳同一結果；也接受 `timeline` |
| `generate_speech_clips` | `clips`（`[{id, text}]`，依順序，最多 100 個）、`output_dir`（絕對路徑）與 `generate_speech` 相同的其他參數（套用到所有片段）。每個片段寫成 `<output_dir>/<id>.<format>`，見「多片段工作」。回傳 `completed`（全部寫入）或 `partial`（附 `recovery`），每個片段各有 path、status、duration_seconds、segments、`warnings`、`timeline`，失敗的片段附 `stage`（`synthesis`／`delivery`）與 `error`；或 `pending` 與 `next`（`get_speech_clips`） |
| `get_speech_clips` | 等待多片段工作並寫檔：`job_id`、`output_dir`、`wait_seconds`、`overwrite`、`timeline`；重複呼叫只寫入仍缺少的片段 |
| `generate_sound_effect` | 一段音效：`prompt`、`seconds`（必填，最多 30）、`output_path`、`model`、`format`、`overwrite`、`seed`、`num_inference_steps`、`cfg_scale`、`wait_seconds`。完成時回傳 path、duration_seconds、sample_rate、channels、format、model、kind、seconds_requested、seed（及 `warnings`）；或 `pending` 與 `next`（`get_sound_effect_job`） |
| `get_sound_effect_job` | 等待音效工作並寫檔：`job_id`、`wait_seconds`、`output_path`、`overwrite` |
| `generate_sound_effect_clips` | 多段音效：`clips`（`[{id, prompt, seconds?, seed?}]`，最多 100 個）、`seconds`（片段未給時的長度）、`output_dir` 與 `generate_sound_effect` 相同的其他參數。回傳 `completed`／`partial`（附 `recovery`）或 `pending` 與 `next`（`get_sound_effect_clips`） |
| `get_sound_effect_clips` | 等待多段音效工作並寫檔：`job_id`、`output_dir`、`wait_seconds`、`overwrite` |
| `cancel_speech_job` | 取消工作（語音與音效皆可）：排隊中立即取消（`cancelled`），執行中在正在生成的那一段（或那一批、那一段音效）完成時停止並捨棄（`cancelling`）；不寫檔；已完成的工作回 `job_finished` |
| `list_speech_jobs` | 服務仍記得的工作，語音與音效皆列（最新的在前；id、`kind`、狀態、聲音、進度、文字或提示開頭）：弄丟 `job_id` 時用來找回，不要重送 |
| `unload_model` | 沒有工作在執行或排隊時立即卸載目前的模型（語音模型，或結束音效 worker），釋放顯存給其他 GPU 工作；否則回 `model_busy`。下一個請求會重新載入 |
| `register_voice` | `name`、`reference_audio_path`（絕對路徑，WAV／FLAC，3–30 秒單人語音）、`description`、`language`、`models`、`replace`、`transcript`（錄音逐字稿，最多 1000 字元；`fish-drama3` 需要）。由 tts-mcp 讀檔上傳；註冊後不必重啟即可用於 `voice`。結果的 `skipped_models` 列出預設目標中跳過的模型與原因。說明中要求：真人的聲音要有使用者明確同意才註冊 |
| `list_models` / `list_voices` / `tts_status` | 唯讀查詢；`list_models` 附 `kind`（`tts`／`sfx`）與 `options`（可傳的選項：`fish-drama3` 只有 `seed`），語音模型附 `sample_rate`、`voice_needs_transcript`，由外部執行環境執行的模型附 `runtime`（是否安裝、權重是否在快取、CPU 專家層數），音效模型附 `sfx`（秒數範圍、取樣率、worker 是否安裝、compile 狀態）；`list_voices` 附 `transcript` 與 `source`（`builtin` 內建、`user` 註冊） |

音效工作的接續方式與語音相同：`pending` 結果的 `next.tool` 一定是同類工作的取回工具。用語音的取回工具（`get_speech_job`／`get_speech_clips`）取音效工作，或反過來，會回 `wrong_job_kind`（附 `tool`：應使用的工具）且不寫任何檔案；MCP 重啟後也一樣（工作種類向服務查詢）。所有工具都拒絕未知參數（`unsupported_parameter`），例如音效工具不接受 `voice`、`language`、`timeline`；模型不支援的選項也一樣，例如對 `fish-drama3` 傳 `language`。

`timeline`：每段一筆 `{index, paragraph, start, end, text}`（秒，相對於輸出檔；不含段間靜音）。段落（空行）一定從新的一段開始，所以一次長呼叫也能依段落切分影片或投影片。預設不回傳，因為它會重複整份輸入文字。`pending` 結果的 `next.arguments` 與錯誤的 `recovery` 會保留 `timeline`。

一次呼叫的送出與等待共用 `wait_seconds` 期限（預設 45 秒，可用 tts-mcp 的環境變數 `LOCAL_TTS_MCP_WAIT` 改成 0–240 秒間的其他值；上限 240 秒；每個 HTTP 請求都在 `asyncio.timeout()` 內，等待網路時逾時即取消；整次呼叫的請求共用期限後 0.5 秒的寬限，讓 `wait_seconds=0` 也能送出，所以網路等待最多比期限晚 0.5 秒結束；期限已過時不再查詢狀態，直接回 `pending`（預估剩餘秒數由工作狀態附帶，不另外查詢）；送出沒收到回應時，剩餘時間不足 1 秒就不再重試），完成時另加音訊下載（≤ 30 秒）與本機寫檔（同步、毫秒級；取消為合作式，不會中斷這段）；長旁白會先回 `status: "pending"` 與 `job_id`、進度與預估剩餘秒數（由服務依本機實測速度計算），再用 `get_speech_job` 接著等，不會重送。錯誤以 tool error 回傳 JSON（`{"error": {"code", "message", ...}}`）；`pending` 結果附 `output_path` 與 `next`（`{"tool": "get_speech_job", "arguments": {job_id, output_path, overwrite?, timeline?}}`），照 `next.arguments` 呼叫即可接續，MCP 重啟後也一樣；明確傳回 `generate_speech` 的同一路徑時沿用其 `overwrite` 設定。工作成立後的錯誤附 `job_id`、`output_path` 與 `recovery`：呼叫中斷（連線、逾時、寫檔）時給出 `get_speech_job` 的參數（JSON）；工作本身失敗（`job_status: "failed"`）或 `unknown_job` 時指示修正後重新 `generate_speech`。未給路徑且 MCP 已重啟時，寫到預設輸出目錄（格式沿用工作格式）。

註冊（在專案根目錄執行）：

```bash
claude mcp add -s user local-tts -- "$PWD/.venv/bin/tts-mcp"
codex mcp add local-tts -- "$PWD/.venv/bin/tts-mcp"
```

Codex 另在 `~/.codex/config.toml` 的 `[mcp_servers.local-tts]` 設 `tool_timeout_sec = 330`（大於一次呼叫的最長時間約 270 秒）、`env = { LOCAL_TTS_MCP_WAIT = "240" }`（每次呼叫等滿 240 秒，長旁白所需的 `get_speech_job` 次數較少；未設時用 45 秒，配合 Codex 預設的 60 秒逾時）與 `default_tools_approval_mode = "approve"`（免核准；未設時每次呼叫都要核准，headless `codex exec` 會直接拒絕）。Claude Code 在 `~/.claude/settings.json` 的 `permissions.allow` 加入 `mcp__local-tts`（未設時第一次呼叫會詢問）。兩者開放後，Agent 可不經詢問在它指定的路徑建立音檔（帶 `overwrite` 時可覆寫）；工具不連外網。

## Agent 使用規則

規則原稿在 `agent-rules/`，用 `scripts/install_agent_rules.sh` 安裝（可重複執行）：

| Agent | 安裝位置 |
|---|---|
| Claude Code | `~/.claude/skills/narration/SKILL.md` 與 `~/.claude/skills/sound-effects/SKILL.md` |
| Codex | `~/.codex/skills/narration/SKILL.md` 與 `~/.codex/skills/sound-effects/SKILL.md` |

兩邊是同一份 skill：平常只有 description 一行進入上下文，任務需要旁白或音效時才載入全文。安裝腳本不寫入 `~/.codex/AGENTS.md`；舊版寫在其中 `<!-- local-tts:begin -->`…`<!-- local-tts:end -->` 與 `<!-- local-tts-sfx:begin -->`…`<!-- local-tts-sfx:end -->` 的區塊會被移除（其餘內容不動，先備份為 `AGENTS.md.bak-local-tts`；標記不成對時什麼都不改並報錯）。

規則內容：觸發情境（影片旁白、簡報配音、教材朗讀、有聲內容；只要文字稿時不觸發）、為耳朵寫稿（數字讀法、`[pause]`、讀錯時換說法，拼音只在 MOSS-TTS 有效）、模型與聲音選擇（預設 Drama 3 不傳 `language`；需要拼音、使用者指定或 Drama 3 未安裝時改用 MOSS-TTS，並傳 `language` 與 `voice`；商用成品先問使用者；未指定 `voice` 時每次呼叫音色不同，多段需同一旁白者時固定同一 `voice`；註冊聲音一律附逐字稿）、輸出放在任務專案目錄、依用途切分檔案（每個場景／投影片一檔，用 `generate_speech_clips` 一次生成）、`pending` 時照 `next` 接續、註冊聲音需使用者同意、旁白完成後可 `unload_model`、交給 ffmpeg 合成的方式與錯誤處理。音效規則：何時使用（非語音的聲音；語音用旁白規則，背景音樂與歌曲不適用）、具體描述聲源與動作、`seconds` ≤ 30、同一成品的所有音效用一次 `generate_sound_effect_clips`、旁白與音效分批生成不交錯（切換模型要數十秒）、用 ffmpeg `adelay`／`amix` 自行放到時間軸、用 ffprobe／volumedetect（及可用時的音訊模型）檢查、不符時換 `seed` 或更具體的描述重生成、`pending` 與錯誤的處理、沒有 MCP 時的 CLI。修改規則後重新執行安裝腳本。

## 設定

| 檔案 | 內容 |
|---|---|
| `config/server.yaml` | 監聽位址／埠（預設 `127.0.0.1:8765`）、佇列上限、閒置卸載秒數、工作保留時間、同步等待上限、切段參數、音效請求上限 `sfx:`（`max_prompt_chars` 2000、`max_clips` 100、`max_total_seconds` 300） |
| `config/models.yaml` | 模型註冊表（`default`、`default_sfx`、每個模型的 `kind`（`tts` 預設／`sfx`）、adapter、HF revision、codec 精度、取樣參數、`batch_size`；音效模型另有 `worker`、`max_seconds`、`sample_rate`、`compile`、`load_timeout_seconds`、`generate_timeout_seconds`；Drama 3 另有權重的 `repo`／`revision`／`file`／`sha256`、`runtime`、`audiocpp`（版本、下載網址與 sha256）、`voice_needs_transcript`、`cpu_expert_layers`、`perf_mode`、`context_length`、`threads`、`max_new_tokens`、兩個逾時） |
| `config/voices.yaml` | 聲音註冊表（名稱、描述、語言、參考音檔、`transcript` 逐字稿、相容模型） |

環境變數：`LOCAL_TTS_CONFIG_DIR`（改用其他設定目錄）、`LOCAL_TTS_PORT`、`LOCAL_TTS_BATCH_SIZE`（覆寫能批次生成的語音模型的 `batch_size`；不能批次的模型，例如 `fish-drama3`，維持 1）、`LOCAL_TTS_DRAMA3_CPU_EXPERT_LAYERS`（0–40，覆寫 Drama 3 的 `cpu_expert_layers`）、`LOCAL_TTS_DRAMA3_PERF_MODE`（`off`／`cuda_perf`，覆寫 Drama 3 的 `perf_mode`）、`LOCAL_TTS_VOICES_DIR`（註冊聲音的目錄）、`LOCAL_TTS_SFX_COMPILE`（`0`／`1`，覆寫音效模型的 `compile`）、`LOCAL_TTS_CACHE_DIR`（編譯結果快取的上層目錄；預設 `$XDG_CACHE_HOME/local-tts`，即 `~/.cache/local-tts`：音效模型 torch.compile 的 Inductor／Triton 快取在其下的 `torch-compile/`，Drama 3 的 CUDA JIT 快取在 `cuda-jit/`，保留到下次載入，讓之後的暖機較快）。

批次生成：`batch_size`（預設 1，即關閉）大於 1 時，參考音色確定後，接下來最多 `batch_size` 段的第一次生成會放進同一次批次；每段仍各自做截斷、漏唸、偏短與持續發聲的判定，需要重試或切分的段落改為逐段處理。實測 B=4 約快 2.4 倍、B=8 約快 3.5 倍，顯存多約 0.7／1.6–2.1 GiB（`docs/batch-bench-report.md`）。批次因顯存不足失敗時，該工作其餘部分改為逐段生成，不會報錯。同一個 `seed` 只在相同 `batch_size` 下產生相同音訊。顯存充足的機器可不改 repo，用 systemd drop-in 設定：`systemctl --user edit local-tts`，加入 `[Service]` 與 `Environment=LOCAL_TTS_BATCH_SIZE=4`。

聲音有兩個來源，修改後都不必重啟服務（下一次使用聲音時自動重新讀取）：

- 內建：`config/voices.yaml`（隨 repo 發佈，參考音檔路徑相對於專案根目錄）。
- 註冊：使用者自己的聲音放在 repo 外的 `$XDG_DATA_HOME/local-tts/voices/`（預設 `~/.local/share/local-tts/voices/`，可用 `LOCAL_TTS_VOICES_DIR` 改），內含 `voices.yaml`（格式相同，路徑相對於該目錄）與參考音檔。用 `tts add-voice`、MCP `register_voice` 或 `PUT /v1/voices/{name}` 新增：上傳的錄音（WAV／FLAC，3–30 秒、單聲道或立體聲、非靜音）轉存為 16-bit WAV，檔名含內容雜湊，取代聲音時排隊中的工作仍讀得到舊檔。名稱不可與內建聲音重複。

逐字稿：`voice_needs_transcript: true` 的模型（`fish-drama3`）複製聲音時需要錄音的逐字稿，註冊時以 `transcript` 提供（去除首尾空白後 1–1000 字元，要和錄音內容完全一致）。未指定 `models` 時，目標是所有能複製聲音的語音模型，但沒有逐字稿時跳過需要逐字稿的模型，聲音的 `language` 不在某模型支援語言內時也跳過它；結果的 `skipped_models` 列出跳過的模型與原因。明確指定這類模型卻沒給逐字稿時回 400 `transcript_required`。手寫的 `voices.yaml` 列出需要逐字稿的模型卻沒有 `transcript` 時，該檔讀取失敗（啟動時為錯誤）。

手動改壞註冊檔時，服務繼續使用上一份有效的聲音，並在 `/health` 的 `voice_config_error` 與 `unknown_voice` 錯誤中說明原因；服務啟動時兩個檔案都必須有效。

### 新增自己的聲音：步驟

聲音目錄（上述 `voices/`）第一次註冊時才會建立；沒有這個目錄時，服務只提供內建聲音，其他功能都照常運作。以下指令在專案根目錄執行。

1. **選片段**：
   - 從錄音中選一段單一說話者、沒有背景音樂與明顯混響的語音。混在音樂裡的語音，先做人聲分離。
   - 模型會模仿參考的音色與說話方式，所以挑語氣最接近想要成品的那一段。
   - 內容的主題要和之後要唸的文字無關（見「已知限制」的照抄問題）。
   - 長度 3–30 秒：3 秒是本服務的下限，與「未指定 `voice` 時，至少 3 秒的片段才拿來當參考」用同一個門檻；30 秒是限制提示長度的保護，兩者都不是模型本身的限制。
2. **切在停頓**：切點落在字與字之間的停頓。切斷一個字，逐字稿就無法和錄音完全一致。先用 `silencedetect` 找停頓，再切出片段：

   ```bash
   ffmpeg -hide_banner -nostats -i SRC -t 10 -af silencedetect=noise=-40dB:d=0.15 -f null - 2>&1 | grep silence_
   ffmpeg -v error -i SRC -ss 0 -to 3.65 ref.wav      # 起訖時間取停頓中的位置
   ```

   `silence_start`／`silence_end` 之間就是停頓。理想切點在停頓的範圍外時（例如字尚未唸完），延到那個字結束後的停頓，不要切在字中間。
3. **寫逐字稿**：逐字寫下片段裡說的話，標點照語氣加。
   - 先用 ASR 打草稿，再人工聽過、逐字核對：短片段的 ASR 常聽錯人名、專有名詞和語尾。
   - 人名用正式寫法。
   - `fish-drama3` 沒有逐字稿就不能用這個聲音；MOSS-TTS 不需要，但附上也無妨。
4. **註冊**：
   - 名稱只能用英數字與 `_-.`。
   - `-l` 是聲音的語言，用來判斷相容的模型。
   - 不指定 `-m` 時，註冊到所有能複製聲音的語音模型。

   ```bash
   tts add-voice NAME "$PWD/ref.wav" -l ja -t "逐字稿" --description "音色、語氣、片段來源" --json
   ```

   結果的 `skipped_models` 應為空，不是空的就看它寫的原因。之後要換片段或逐字稿時加 `--replace`。
5. **試生成並檢查**：
   - 用和參考無關的短句試生成，並用 `--seed` 固定結果，方便比較。
   - 聽音色像不像；用 ASR 轉回文字，和原文比對（中英文可用 `scripts/asr_compare.py`）。
   - 不像、或出現原文沒有的內容時，換一段片段，再用 `--replace` 註冊。

   ```bash
   tts say "今天天氣很好，我打算下午去公園散步。" -v NAME -o "$PWD/outputs/NAME_test.wav" --seed 7 --json
   ```

6. **保留原始錄音**：服務只保存轉存後的片段。之後要重切片段，需要原始錄音。

真人的聲音，要先取得本人同意才能註冊；Drama 3 的授權也禁止未經同意模仿可辨識的真人聲音（見「Fish Audio Drama 3」）。

## HTTP API

| 方法 | 路徑 | 說明 |
|---|---|---|
| GET | `/health` | 服務狀態、已載入模型、`default_model`／`default_sfx_model`、佇列長度、執行中工作、GPU 記憶體、`estimates`（語音模型實測的 RTF、音效模型每段秒數 `clip_seconds`，以及載入秒數）、`sfx`（各音效模型：是否載入、worker 是否安裝、權重是否已在快取、worker pid、compile 狀態）、`runtimes`（由外部執行環境執行的語音模型，即 `fish-drama3`：是否載入、是否安裝、權重是否在快取、子程序 pid、CPU 專家層數、context 長度、取樣率）、`voice_config_error`（註冊檔無法讀取時的原因，否則 null） |
| GET | `/v1/models` | 模型清單：id、`kind`、是否為該類的預設、是否已載入、支援語言、能力、可用選項；語音模型附 `batch_size`、`sample_rate`、`voice_needs_transcript`（外部執行環境的模型另附 `runtime`），音效模型附 `sfx` |
| POST | `/v1/models/unload` | 立即卸載模型：回 `{"unloaded": 模型 id 或 null, "gpu": …}`；有工作執行或排隊時回 409 `model_busy` |
| GET | `/v1/voices?model=` | 聲音清單：name、描述、語言、相容模型、`transcript`（沒有時為 null）、`source`（`builtin`／`user`） |
| PUT | `/v1/voices/{name}?description=&language=&models=&replace=&transcript=` | 註冊聲音：本體是錄音檔本身（上限 16 MiB）；新增回 201、取代回 200；回應附 `skipped_models` |
| DELETE | `/v1/voices/{name}` | 移除註冊的聲音（內建聲音回 409 `voice_not_removable`） |
| POST | `/v1/audio/speech` | 同步生成，直接回傳音訊 bytes（OpenAI 相容子集） |
| POST | `/v1/jobs` | 非同步生成，回傳 202 與工作 ID（長旁白用，避免呼叫端逾時）；以 `clips` 取代 `input` 時為多片段工作 |
| POST | `/v1/sfx/jobs` | 音效工作（只有非同步），回傳 202；見「音效」 |
| GET | `/v1/jobs` | 服務仍記得的工作摘要（最新的在前）：id、狀態、模型、聲音、格式、時間、進度、字數、文字開頭（80 字）、失敗時的 `error_code` |
| GET | `/v1/jobs/{id}?wait=` | 工作狀態：queued／running／succeeded／failed、佇列位置、段落進度（開始生成時即有 `segments_total`）、`estimated_remaining_seconds`、結果中繼資料（含 `warnings`、`timeline`）或錯誤。`wait`（0–30 秒）為 long poll：工作結束、狀態或進度改變時立即回應，否則等滿 `wait` 秒 |
| DELETE | `/v1/jobs/{id}` | 取消工作：排隊中 → 200，工作變為 failed（code `cancelled`）；執行中 → 202（`cancel_requested: true`），正在生成的那一段（或那一批）完成時即停止，之後一定以 failed（code `cancelled`）結束，即使當時已生成完畢或因其他錯誤失敗；重複取消 → 200；已完成 → 409 `job_finished` |
| GET | `/v1/jobs/{id}/audio?clip=` | 取得完成工作的音訊；多片段工作必須以 `clip` 指定片段 id |

請求本體（`/v1/audio/speech` 與 `/v1/jobs` 相同）：

| 欄位 | 必填 | 說明 |
|---|---|---|
| `input` | ✔ | 要朗讀的文字（上限 20000 字元）。支援 `[pause 1.5s]` 停頓標記；空行視為段落 |
| `model` | | 省略時用 `models.yaml` 的 `default` |
| `voice` | | 省略時不使用已註冊的聲音；同一次呼叫內，以第一個合格片段作為後續片段的參考，維持音色一致 |
| `response_format` | | `wav`（預設，16-bit PCM）、`flac`、`mp3` |
| `language` | | **擴充欄位**：語言代碼或名稱（`zh`、`en`、`Chinese`…）；已知語言時建議提供。只有選項（`/v1/models` 的 `options`）含 `language` 的模型接受；`fish-drama3` 自行判斷語言，傳入時回 `unsupported_parameter` |
| `seed` | | **擴充欄位**：整數亂數種子（0 至 2³²−1）；只在相同 `batch_size` 下可重現 |

其他欄位（如 OpenAI 的 `speed`、`instructions`）一律回 `unsupported_parameter`，不會被靜默忽略；未知的查詢參數也一樣。請求本體上限 256 KiB（解析前檢查；註冊聲音的上傳為 16 MiB）。

### 多片段工作

`POST /v1/jobs` 以 `clips: [{"id": "s01", "input": "..."}, ...]` 取代 `input`（兩者擇一；`/v1/audio/speech` 不接受 `clips`），一次生成多個各自獨立的音訊，例如每頁投影片一個檔。其他欄位套用到所有片段。

- 限制：1–100 個片段；`id` 為 1–64 個英數字或 `_-.`（以英數字開頭，會成為檔名），不可重複；字數與 `[pause]` 上限以所有片段合計。
- 所有片段的分段依序排成一列生成，所以短片段也能共用批次（`batch_size` > 1 時）。每個片段各自拼接，段落、`[pause]` 與時間軸都只在片段內計算，片段之間不加靜音。
- 未指定 `voice` 時，整個工作共用一個參考：第一個至少 3 秒的片段之後的片段都用它，在它之前較短的片段會重新生成。所有片段都不到 3 秒時無法共用，結果的 `warnings` 會提醒改用 `voice`。
- 某段最終失敗（`segment_failed`、`segment_truncated`）只讓該片段失敗，其餘照常完成；全部片段都失敗時整個工作失敗（錯誤附 `clips`）。其他錯誤（取消、顯存不足、載入失敗）讓整個工作失敗。
- 結果的 `clips` 每個片段一筆：`id`、`status`（`succeeded`／`failed`）、`segments`，成功時有 `duration`、`bytes`、`sha256`、`warnings`、`timeline`，失敗時有 `error`（用戶端以 `sha256` 判斷目標檔是否已是這段音訊，重複取回時不再下載）；工作層級的 `duration`、`bytes` 為成功片段的合計，`warnings` 為工作層級的提醒。工作摘要與狀態另有 `clips`／`clips_total`。

`POST /v1/jobs` 與 `/v1/audio/speech` 接受 `Idempotency-Key` 標頭（1–128 個可列印 ASCII 字元）：用同一個鍵重送，會拿回第一次建立的工作，不會再生成一次。`tts` CLI 與 `tts-mcp` 每次送出都帶新鍵；送出後沒收到回應（連線中斷、逾時）時，會用同一個鍵重試最多 2 次。

音訊回應標頭（`X-TTS-Model`、`X-TTS-Voice`、`X-TTS-Language` 以 percent-encoding 編碼，名稱可含中文）：`X-TTS-Job-Id`、`X-TTS-Model`、`X-TTS-Voice`、`X-TTS-Duration`、`X-TTS-Sample-Rate`、`X-TTS-Channels`、`X-TTS-Segments`、`X-TTS-Language`、`X-TTS-Retries`、`X-TTS-Splits`（截斷切分次數）。輸出格式依模型：MOSS-TTS 為 48 kHz 立體聲，Drama 3 為 44.1 kHz 單聲道（`/v1/models` 的 `sample_rate`）。

```bash
curl -s localhost:8765/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"你好，歡迎收看。","voice":"demo_zh_female"}' -o hello.wav
```

### 音效

`POST /v1/sfx/jobs`（202，只有非同步；沒有同步端點）。工作的查詢、long poll、取消、音訊取回、`Idempotency-Key`、`max_result_bytes` 與保留時間都和語音工作共用 `/v1/jobs…` 端點；同一個 `Idempotency-Key` 只比對同一類的送出，語音與音效不會混淆。

| 欄位 | 必填 | 說明 |
|---|---|---|
| `prompt` + `seconds` | 二擇一 | 一段音效；取回時不帶 `clip` |
| `clips` | 二擇一 | `[{id, prompt, seconds?, seed?}]`，1–`max_clips` 個；`id` 規則同語音的多片段工作；片段沒有 `seconds` 時用最外層的 `seconds` |
| `seconds` | ✔ | 每段秒數，有限數值，0.1–30（模型的 `max_seconds`）；沒有預設值。模型以 0.1 秒為單位 |
| `model` | | 省略時用 `models.yaml` 的 `default_sfx` |
| `seed` | | 0 至 2³²−1。多片段時片段 i 未指定 `seed` 時用 `seed + i`；完全未指定時由服務隨機產生，結果中回報 |
| `response_format` | | `wav`（預設）、`flac`、`mp3` |
| `num_inference_steps` / `cfg_scale` | | 取樣覆寫（預設 100／4.0；範圍 1–500／1–20） |

限制（`config/server.yaml` 的 `sfx:`）：每個提示最多 2000 字元、每個工作最多 100 段、所有段合計最多 300 秒。其他欄位（如 `voice`、`language`、`input`、`timeline`）回 `unsupported_parameter`。

- 不做任何語音專用的處理：不切句、不依時長重試、不去除靜音、沒有聲音參考與 `[pause]`。每段各生成一次；模型回報某段失敗只讓該段失敗（`sfx_generation_failed` 等），全部失敗時整個工作失敗；worker 結束或無回應讓整個工作失敗。
- 取消：排隊中立即取消；執行中在正在生成的那一段完成後停止，該段捨棄。
- 結果：48 kHz 單聲道；`kind: "sfx"`、`duration`、`seconds_requested`、`seed`、`generation_seconds`（多段時在每段的 `clips` 中）與 `warnings`（例如沒有 C 編譯器而未編譯）。工作狀態的進度為 `clips_done`／`clips_total`；`estimated_remaining_seconds` 依每段秒數計算（與長度無關），模型未載入時加上載入（含編譯暖機）時間，兩者都依本機實測更新。
- 音訊標頭：`X-TTS-Job-Id`、`X-TTS-Kind`（`sfx`）、`X-TTS-Model`、`X-TTS-Duration`、`X-TTS-Sample-Rate`、`X-TTS-Channels`、`X-TTS-Seed`。
- 語音端點（`/v1/audio/speech`、`/v1/jobs`）指定音效模型，或音效端點指定語音模型，回 400 `wrong_model_kind`，附 `available`（正確種類的模型）。

速度與顯存（擁有者機器上獨立測試的結果，不是在本服務中量測）：啟用 compile 時，每次載入模型有一次約 30–100 秒的暖機，之後每段約 14 秒、與長度無關（模型每次都對完整 30 秒的 latent 去噪）；未編譯時每段 36 秒以上；顯存約 16 GB。

```bash
curl -s localhost:8765/v1/sfx/jobs -H 'Content-Type: application/json' \
  -d '{"clips":[{"id":"door","prompt":"A heavy wooden door slams shut","seconds":3}],"seed":1}'
```

### 錯誤

錯誤一律為 `{"error": {"code": ..., "message": ..., ...}}`：

| code | HTTP | 說明 |
|---|---|---|
| `unknown_model` / `unknown_voice` | 404 | 附 `available` 列出可用項目；註冊檔無法讀取時 `unknown_voice` 另附 `voice_config_error` |
| `incompatible_voice` | 400 | 聲音不支援該模型 |
| `unsupported_parameter` / `unsupported_format` / `unsupported_language` | 400 | 附可用清單 |
| `empty_input` / `input_too_long` / `invalid_pause` / `invalid_request` | 400 | `invalid_pause`：單一 `[pause]` > 60 秒或總計 > 600 秒 |
| `body_too_large` | 413 | 請求本體超過 256 KiB |
| `queue_full` | 503 | 佇列已滿（含 `Retry-After`）；稍後重試 |
| `results_full` | 503 | 尚未過期的完成音訊已佔用 `max_result_bytes`（預設 4 GiB）記憶體（含 `Retry-After`）；稍後重試 |
| `sync_timeout` | 504 | `/v1/audio/speech` 超過 `sync_timeout_seconds`（預設 1800 秒）仍未完成；附 `job_id`，工作繼續執行，改用 `/v1/jobs/{id}` 查詢，不要重送 |
| `segment_truncated` | 500 | 某段切細重試後仍被截斷；附 `segment`（段落索引）與 `text` |
| `segment_failed` | 500 | 某段重試後輸出仍異常（過短／空白）；附 `segment` 與 `text` |
| `model_load_failed` / `gpu_out_of_memory` / `internal_error` | 500 | 生成時發生的例外附 `segment`（段落索引）。Drama 3 的 `gpu_out_of_memory` 附 `cpu_expert_layers` 與 `override_env`，訊息說明可提高 `LOCAL_TTS_DRAMA3_CPU_EXPERT_LAYERS` |
| `unknown_job` / `job_not_finished` | 404 / 409 | `job_not_finished` 附 `job_status`（queued／running） |
| `cancelled` | 409 | 工作已被取消（工作狀態為 failed）；需要時重新送出 |
| `job_finished` | 409 | 取消已完成的工作；附 `job_status` |
| `model_busy` | 409 | 卸載時仍有工作執行或排隊；附 `running_job`、`queue_length`、`estimated_idle_seconds` |
| `voice_exists` / `voice_not_removable` | 409 | 註冊的名稱已存在（取代要帶 `replace`；內建聲音不可取代）／內建聲音不可移除 |
| `invalid_voice_name` / `invalid_audio` | 400 | 名稱限英數字與 `_-.`（最多 64 字）／錄音無法解碼、不是 3–30 秒、超過 2 聲道或為靜音 |
| `voice_config_error` | 500 | 註冊檔無法讀取，修正或移除後再註冊 |
| `invalid_clip_id` | 400 | 多片段工作的片段 id 不合規則或重複；附 `ids` |
| `clip_required` / `unknown_clip` | 400 / 404 | 取多片段工作的音訊時未指定或指定了不存在的 `clip`；附 `clips` |
| `clip_failed` | 409 | 該片段生成失敗；附 `clip` 與 `clip_error` |
| `wrong_model_kind` / `no_sfx_model` | 400 | 語音請求指定音效模型或反之（附 `model_kind`、`available`）／沒有設定音效模型 |
| `invalid_seconds` / `too_many_seconds` | 400 | 音效：`seconds` 缺少或超出範圍（附 `min_seconds`、`max_seconds`）／合計超過 `max_total_seconds` |
| `sfx_worker_not_installed` / `model_weights_missing` / `gpu_unavailable` | 503 | 音效：worker 環境未安裝（附 `install_command`）／權重不在快取（附 `download_command`）／沒有可用的 NVIDIA GPU |
| `sfx_worker_failed` / `sfx_worker_timeout` | 500 | 音效 worker 啟動失敗、結束或無回應（逾時的 worker 會被終止並回收）；下一個工作會啟動新的 worker |
| `sfx_generation_failed` / `sfx_invalid_output` | 500 | 某段音效失敗（只讓該段失敗） |
| `model_unload_failed` | 500 | 模型無法卸載（例如 worker 無法回收）；在它釋放之前不會載入其他模型 |
| `model_not_installed` | 503 | Drama 3：audio.cpp 伺服器或 CUDA 12 函式庫未安裝，或伺服器找不到函式庫（附 `install_command`）；送出時就檢查 |
| `model_runtime_failed` / `model_runtime_timeout` | 500 | Drama 3：audio.cpp 伺服器啟動失敗、結束、回應無效，或載入／生成逾時（`load_timeout_seconds`／`generate_timeout_seconds`）；伺服器會被終止並回收，下一個工作重新啟動它 |
| `model_request_rejected` | 500 | Drama 3：audio.cpp 拒絕了某段請求（伺服器仍在執行） |
| `unsupported_markup` | 400 | Drama 3：輸入含 `<|...|>` 控制標記（例如 `<|speaker:0|>` 說話人標記，目前不支援）；附 `token` |
| `transcript_required` / `invalid_transcript` | 400 | 註冊聲音時明確指定需要逐字稿的模型卻沒給 `transcript`（附 `model`）／逐字稿空白或超過 1000 字元 |
| `clips_job` / `not_a_clips_job` | — | 用戶端：工作種類與取回方式不符（多片段工作用 `get_speech_clips`／`get_sound_effect_clips`／`tts job -d`，一般工作用 `get_speech_job`／`get_sound_effect_job`／`tts job -o`） |
| `wrong_job_kind` | — | 用戶端（MCP）：用語音的取回工具取音效工作或反之；附 `tool`（應使用的工具），不寫檔 |
| `download_incomplete` | — | 用戶端：同一次呼叫的音訊下載超過 30 秒，未寫入的片段再呼叫一次即可 |

## Fish Audio Drama 3（預設語音模型）

`fish-drama3` 是 [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3)（35B MoE、每個 token 啟用 3B）的 Q4_K_S GGUF 版（[Jmica/Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) V2，固定 revision），由 [audio.cpp](https://github.com/0xShug0/audio.cpp) v0.9.6 的預編譯伺服器執行。它是預設的語音模型（2026-11-28 經專案擁有者同意，由 MOSS-TTS 改為 Drama 3）：MOSS-TTS 在沒有指定聲音時，第一段常常唸成聽不懂的內容（中文長文不帶聲音，6 個 seed 都發生；Drama 3 都唸對，見 [docs/drama3-report.md](docs/drama3-report.md)）。要用 MOSS-TTS 時明確指定 `model: "moss-tts-local-v1.5"`（CLI `-m moss-tts-local-v1.5`），並傳 `language` 與 `voice`。安裝見「安裝」。

**授權（Built with Fish Audio）**：權重採 [Fish Audio Community License v1.0](https://huggingface.co/fishaudio/drama-3)（不是 Apache-2.0）。重點（以授權全文為準）：

- 研究與非商業用途免費。
- 商業用途只在「你與關係企業合計的年營收低於 50 萬美元」時免費；達到門檻後 30 天內要通知 Fish Audio，90 天過渡期後需另簽商業授權。
- 不授權 Hosted Service：不能把它開放給第三方，讓他們用自己的文字或聲音樣本生成語音（API、網站等）。替自己的內容生成旁白、或替客戶生成成品音檔不算。本服務只綁 127.0.0.1，不要對外開放。
- 不可未經本人同意模仿可辨識的真人聲音；不可用它的輸出訓練其他語音模型。
- 散布或提供使用它的產品時，要明顯標示 "Built with Fish Audio"。
- audio.cpp 是 Apache-2.0（ShugoAI LLC）；CUDA 12 函式庫來自 NVIDIA 的 PyPI wheels。出處見 [NOTICE](NOTICE)。

**和 MOSS-TTS 的差異**：

| | MOSS-TTS | Drama 3（預設） |
|---|---|---|
| 輸出 | 48 kHz 立體聲 | 44.1 kHz 單聲道（兩者的檔案不能直接 `-c copy` 串接） |
| `language` | 支援（建議提供） | 不接受（自行判斷語言），傳入時回 `unsupported_parameter`；`options` 只有 `seed` |
| `[pause Xs]` | 模型自己停頓 | 服務在標記處切段，插入精確長度的靜音（模型本身會把 `[pause 2s]` 停成約 5 秒） |
| 拼音修正讀音 | 支援 | 不支援（`capabilities.pinyin: false`） |
| `<\|speaker:N\|>` 等控制標記 | — | 目前不支援，回 `unsupported_markup`；`[laughs]` 這類方括號標記照原樣送給模型 |
| 聲音 | 參考音檔 | 參考音檔加逐字稿（`transcript`）；沒有逐字稿的聲音不能用 |
| 未指定 `voice` | 第一段 ≥ 3 秒的輸出當參考 | 同，參考是那一段的音訊 token（`vq_codes`）與文字 |
| 批次生成 | `batch_size`／`LOCAL_TTS_BATCH_SIZE` | 不支援（永遠逐段） |

**資源與設定**（`config/models.yaml`）：`cpu_expert_layers`（預設 40，0–40；放在 CPU 計算的 MoE 專家層數，可用 `LOCAL_TTS_DRAMA3_CPU_EXPERT_LAYERS` 覆寫）在 24 GB 筆電 GPU 上的實測：40 → 整卡顯存峰值約 10.5–12 GB、RTF 約 0.63–0.69；24 → 約 19 GB、0.51；12 → 23.7 GB（太接近上限）、0.43。數字越小越快、但用的顯存越多；顯存不足時回 `gpu_out_of_memory`，訊息會建議調高這個值。之後以 30 秒段落、生成期間取樣的實測（`docs/speed-report.md`，加 `cuda_perf`）：20 → 整卡峰值約 20 GB、RTF 0.44；16 → 21.6 GB、0.40；8 → 24.1 GB，在服務中顯存不足崩潰過一次。峰值比載入後的用量高約 3 GB，選層數時要再留 2 GB 以上給其他程式。`perf_mode`（預設 `"off"`，或 `"cuda_perf"`；可用 `LOCAL_TTS_DRAMA3_PERF_MODE` 覆寫）是 audio.cpp 的效能預設組（fused MoE、裝置端取樣等），同一個 `seed` 的輸出會不同；專家層多在 GPU 時才明顯（8 層：RTF 0.42 → 0.35），全在 CPU 時只有 0.72 → 0.67。在 YAML 裡 `off` 要加引號，否則會被讀成布林值而報錯。`context_length` 4096（足夠一個 30 秒參考加一段 30 秒的輸出）、`max_new_tokens` 2048（每段約 95 秒上限）、`threads`（預設 `auto`：實體核心數，最多 16；也可寫數字）、`load_timeout_seconds` 600、`generate_timeout_seconds` 600。

**載入與執行**：載入時啟動 audio.cpp 伺服器子程序（只聽 127.0.0.1 的隨機埠，設定檔放在只有自己可讀的暫存目錄），等到模型可用；權重已在系統快取時約 5–15 秒。發行檔沒有新 GPU（sm_90 以後）的機器碼，第一次載入後的第一段要多約 40 秒編譯 CUDA kernel；結果存在服務專用的 JIT 快取（`LOCAL_TTS_CACHE_DIR` 下的 `cuda-jit/`，上限 4 GiB；機器自己設了 `CUDA_CACHE_PATH`／`CUDA_CACHE_MAXSIZE` 時以它為準），之後的載入就不再需要。卸載、閒置卸載與切換模型時結束並回收子程序；伺服器結束、無回應或回應異常時，該工作以 `model_runtime_failed`／`model_runtime_timeout` 失敗，下一個工作會重新啟動它。服務被強制結束時子程序也會跟著結束。

## 長文處理

1. 依句界（`。！？；…`、英文句點）切句，`[...]` 標記不拆；過長的句子再依逗號切
2. 依估計時長把句子打包成段（預設每段 ≤ 30 秒）
3. 每段生成上限依估計時長設定（≤ `max_new_tokens`）；達上限視為截斷 → 切成兩半重試（最多 2 層；子段同樣處理邊界 `[pause]` 與參考音色）
4. 輸出比估計短太多（< 0.3× 估計 − 0.5 秒，視為漏唸）或長太多（> 2.2× 估計 + 3 秒，視為模型唸完後繼續發聲）→ 重試（最多 2 次）；最終失敗回報段落索引（`segment_failed`）。介於 0.3× 與 0.7× 之間（可能漏了一句；實測漏一整句的英文段為 0.66×，129 個正常段落最低 0.75×）也重試，重試後仍偏短時保留最長的一次，不報錯，但在結果的 `warnings` 註明是哪一段，並附該段文字。實測正常語音多為估計的 0.75–2.1 倍（中文約 1.5 倍）
5. 去除每段首尾靜音後拼接：段間 0.35 秒、段落間 0.8 秒；位於段首尾的 `[pause]` 轉為實際靜音。模型本身不照 `[pause]` 停頓時（Drama 3：實測 `[pause 2s]` 變成約 5 秒），每個 `[pause]` 都會切出新的一段，停頓成為精確長度的靜音，且該處不再加段間靜音；時間軸每段一筆
6. 有 `voice` 時每段用同一參考音檔；未指定時以第一段（≥ 3 秒）的輸出作為後續段的參考，維持音色一致；在它之前的較短片段（例如標題）會用該參考重新生成一次
7. `batch_size` > 1 時，參考音色確定後的段落以批次生成第一次嘗試（見「設定」）；結果中繼資料的 `batch_size` 是實際生成過的最大批次（沒有批次，例如只有一段或一開始就顯存不足時為 1）

## 已知限制

- **模型錯讀與偶發漏字**：整句漏唸通常會讓該段明顯偏短而觸發重試（見「長文處理」第 4 點）；MOSS-TTS 偶爾會讀錯字（實測如「請求」「閒置」「過去」、罕用字「逕流」），也可能漏掉片段開頭幾個字（第 4 步 `scene03.wav` 漏了「計時器一響」）。句中少幾個字的漏唸是模型本身的問題，服務端不另加防護（時長檢查抓不到）。需要完整性保證時，用 `scripts/asr_compare.py` 回轉比對並人工聆聽；讀音可用拼音或常用字形修正（見 Agent 規則）。
- **參考音檔的內容會被照抄**：目標文字與參考音檔講的主題相近時，模型可能把參考音檔的詞句唸進輸出。實測 `demo_zh_female`（參考音檔唸「太陽系八大行星之一」）生成「太陽系的介紹。」等介紹太陽系的句子時，輸出變成「太陽系八大行星之一」，時長正常，所以時長檢查抓不到（`docs/clips-accept-report.md`）。選擇與內容主題無關的參考音檔；註冊聲音時也一樣。
- **未指定 `voice` 的音色**：同一次呼叫（含同一個多片段工作）內維持一致，不同呼叫之間音色不同；多段需同一旁白者時請固定 `voice`，或用多片段工作一次生成。
- 服務只綁定 `127.0.0.1`，沒有身分驗證；不要對外開放埠。Drama 3 的 audio.cpp 子程序同樣只聽 127.0.0.1（隨機埠、無驗證），同一台機器上的其他程式可以連到它。
- **Drama 3**：只在這台 24 GB 筆電 GPU 上實測過；需要約 18 GiB 以上的空閒記憶體（專家層在 CPU）。`<|speaker:N|>` 多說話人標記、串流與 `language` 都不支援；中文多音字不能用拼音修正。

## 測試

```bash
.venv/bin/python -m pytest -q tests          # 切段、重試／截斷、排程與 API（假 adapter，不需 GPU）
```

單元測試不需要 worker 環境或 GPU：音效部分用假 adapter，以及用服務自己的 Python 執行的假 worker 腳本（`tests/fake_sfx_worker.py`）測試真正的傳輸層。Drama 3 的 adapter 對著假的 audio.cpp 伺服器（`tests/fake_audiocpp_server.py`）測試：子程序的啟動、停止與回收、送出的請求內容、回應檢查，以及崩潰、卡住、回應過大或格式錯誤、顯存不足與埠被佔用等情況。

Drama 3 實測（服務需在執行中，並已安裝 Drama 3；約 15 分鐘）：`scripts/drama3_run.sh outputs/drama3-accept/<名稱> [中文聲音] [英文聲音]`，檢查 CLI 的錯誤情境（`language`、控制標記、逐字稿規則）、中英文長文（有無聲音）、context 的最壞情況（28 秒參考加約 29 秒的一段），再以 `scripts/drama3_mcp_stdio.py` 經 stdio 驅動 `tts-mcp` 生成同樣四種。每次生成只在生成期間持有 `~/.cache/gpu-test.lock`（可用 `GPU_LOCK` 改）。

音效實測（需要 GPU 與 worker 環境）：`scripts/sfx_run.sh outputs/sfx/<名稱> [埠]` 從這個 checkout 在非預設埠（預設 8791）啟動服務並執行 `scripts/sfx_smoke.py`（一段音效與 3 段工作，檢查取樣率、時長、非靜音，以及語音 → 音效 → 語音的切換）；埠已被佔用時拒絕執行。先卸載常駐服務的模型（`tts unload`），避免兩份模型搶顯存。`scripts/sfx_mcp_stdio.py <輸出目錄> [埠]` 經 stdio 驅動 `tts-mcp` 的音效工具（需要該埠上的服務正在執行）。

第 4 步驗收（服務需在執行中，約 20 分鐘）：`scripts/step4_all.sh <工作目錄> outputs/step4/<名稱>`。先讓 Claude Code 與 Codex 的正例同時執行（共用 GPU 佇列），再單獨依序跑反例；單一 Agent 或部分任務用 `scripts/step4_run.sh <工作目錄> <輸出目錄> [任務...]`，但反例必須在沒有其他工作時執行。以 headless 模式交給兩個 Agent 實際任務（prompt 不提到 TTS 工具）：製作有旁白的短片、把教材做成可聽的版本，以及只要文字稿的反例。斷言在 `scripts/step4_check.py`：
- 正例：有工具呼叫與完成結果，音檔位於任務目錄且可解碼；
- 影片：20–30 秒，涵蓋所有片段，場景切點對齊各段旁白；
- 反例：沒有任何工具呼叫或 CLI／HTTP 存取，服務日誌也沒有工作入列；
- 每段音檔與成品影片都以 ASR 和 Agent 送出的文字比對。

工作目錄需在本專案之外（避免讀到本專案的 AGENTS.md／CLAUDE.md），且須為新目錄或此腳本建立過的目錄。成品與 ASR 都以 `<輸出目錄>` 下經雜湊驗證的副本為準；`STEP4_RECHECK=1` 只重跑檢查，但需要原工作目錄仍在（放在 `/tmp` 時，重開機後就會消失）。ASR 未解決的項目需要有人聆聽，並記錄在 `<輸出目錄>/<agent>/asr_review.tsv`；只有結論為 `ok` 才會放行。

ASR 比對（`scripts/asr_compare.py`）會把每個漏字、多字的地方剪出來重新轉寫確認，以排除 Whisper 自身的跳字與幻覺。驗證比對本身：`scripts/asr_validation.sh outputs/step4/asr_validation`（已知缺陷必須判 FAIL、正常音檔必須判 PASS）。驗證集與所有實測產物都在 `outputs/`，因內含本機路徑與大型音訊而不納入 repo；報告（`docs/`）記錄了結果。

第 3 步實測（服務需在執行中）：`scripts/step3_run.sh outputs/step3/<名稱> [--agents]`，涵蓋 CLI 各種成功／錯誤情境、Windows 路徑、`--no-wait` 後取回，以及經 stdio 驅動 `tts-mcp` 的長文 pending 流程。

第 2 步完整實測（會暫停 systemd 服務、跑完再啟動；約 25 分鐘）：`scripts/step2_run.sh outputs/step2/<名稱>`，包含佇列／FIFO、長文、閒置卸載、強制截斷切分、ASR 回轉比對（`scripts/asr_compare.py`）與說話人一致性（`scripts/speaker_consistency.py`），原始紀錄全部存在輸出目錄。

## 授權

本專案以 [Apache License 2.0](LICENSE) 授權。相依的 MOSS-TTS（含 MOSS-SoundEffect v2.0 的程式）與內附的 demo 參考音檔同樣是 Apache-2.0，出處見 [NOTICE](NOTICE)；模型權重從 Hugging Face 下載，依其模型頁面的授權使用（MOSS-SoundEffect-v2.0 的模型頁面標示 Apache-2.0）。選用的 Fish Audio Drama 3 權重採 Fish Audio Community License v1.0（商用與 Hosted Service 有限制，見「Fish Audio Drama 3」；Built with Fish Audio），執行它的 audio.cpp 是 Apache-2.0；兩者都不隨本 repo 散布，由 `scripts/install_fish_drama3.sh` 下載。
