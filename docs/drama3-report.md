# Fish Audio Drama 3 接入與 MOSS-TTS 比較

日期：2026-11-28。對象：第二個語音模型 `fish-drama3`（Fish Audio Drama 3，[Jmica/Drama-3-GGUF](https://huggingface.co/Jmica/Drama-3-GGUF) V2 的 Q4_K_S，revision `060acc8e`，由 audio.cpp v0.9.6 的預編譯伺服器執行），以及它帶來的服務端改動（`[pause]` 切段、聲音逐字稿、`LOCAL_TTS_BATCH_SIZE` 只套用到能批次的模型、子程序共用的 `ChildProcess`）。預設模型維持 `moss-tts-local-v1.5`。原始紀錄在 `outputs/drama3-compare/` 與 `outputs/drama3-accept/`（不進 repo）。

## 方法

- 機器：RTX 5090 Laptop GPU 24 GB（WSL2），接電源；106 GB RAM。比較時 GPU 沒有其他工作（閒置 0.5–0.9 GB）。
- 兩個模型都經正式服務（8765 埠）與 `tts` CLI 生成，文字相同（`outputs/drama3-compare/texts/`：中文長文「臺灣的地震與颱風」2 段、含一個 `[pause 1s]`；英文長文「帝王蝶遷徙」2 段、含一個 `[pause 1s]`；中文短文），`seed` 11。MOSS 傳 `language`，Drama 3 不傳（它不接受）。有聲音的組合：中文 `rw_teacher`、英文 `demo_en`。
- MOSS 用這台機器的設定 `LOCAL_TTS_BATCH_SIZE=4`（批次生成）；Drama 3 不能批次，逐段生成。
- 時間取服務日誌的工作時間（不含載入）；顯存為每 0.5 秒取樣的 `nvidia-smi` 整卡用量。
- Drama 3：`cpu_expert_layers` 40（預設）、`context_length` 4096、上游取樣參數。

## 結果

### 速度與資源

| 項目 | MOSS-TTS（B=4） | Drama 3 |
|---|---|---|
| 載入 | 15.2 秒 | 12.5 秒（權重已在系統快取；冷快取時曾約 1 分鐘） |
| 整卡顯存峰值 | 13.5 GB | 10.5 GB（10,767 MiB） |
| 記憶體（RAM） | — | audio.cpp 伺服器常駐 17.7 GiB（專家層在 CPU） |
| 中文長文，無聲音 | 48.2 秒音訊／44.3 秒（RTF 0.92） | 49.3／70.9 秒（1.44；含載入後第一段約 36 秒的暖機；已載入時 49.3／33.0，0.67） |
| 英文長文，無聲音 | 58.9／33.7（0.57） | 66.2／44.6（0.67） |
| 中文長文，`rw_teacher` | 51.7／18.0（0.35） | 52.1／36.1（0.69） |
| 英文長文，`demo_en` | 55.7／17.4（0.31） | 65.0／43.7（0.67） |
| 中文短文，無聲音 | 17.6／10.6（0.60） | 15.5／10.4（0.67） |

- Drama 3 的速度和有沒有聲音、哪種語言無關，RTF 約 0.67–0.69；MOSS 開了批次時，有聲音的長文快一倍。MOSS 無聲音的第一段要逐段生成（還沒有參考音色），所以中文長文較慢。
- Drama 3 每次載入後的第一段多約 36 秒（第一段 10.6 秒音訊花 45.5 秒）。
- 同一個 `seed`、同樣文字經 CLI 與 MCP 生成的長度完全相同（49.257 秒），Drama 3 在同一設定下可重現。
- `cpu_expert_layers` 的取捨（獨立伺服器，接入前量測）：40 → 顯存約 12 GB、RTF 0.63；24 → 19 GB、0.51；12 → 23.7 GB、0.43。

### 時長與停頓

- 每段實際時長 ÷ 估計時長：Drama 3 13 段 1.06–1.41（中位數 1.26），MOSS 9 段 1.03–1.60（中位數 1.16）；都在 0.7–2.2 的門檻內，沒有重試、切分或 `warnings`。
- `[pause 1s]`：Drama 3 在標記處切段，兩段之間正好 1.000 秒（10.635 → 11.635 秒）。接入前直接送給模型時，`[pause 2s]` 變成約 5 秒。

### ASR 與音色

以 Qwen3-ASR（`asr --lang zh-tw`／`--lang en`）轉寫後和原文比對（中文以字計 CER、英文以詞計 WER；忽略標點與 `[pause]`，「臺／台」視為相同）：

| 組合 | MOSS-TTS | Drama 3 |
|---|---|---|
| 中文長文，無聲音 | **CER 12.6%**（第一段被改寫：「一千次」→「五千次」、「建築法規規定新的大樓」→「江朝華規劃新的道路」、「趴下、掩護、穩住」→「應付挽救」） | 0% |
| 中文長文，`rw_teacher` | 0% | 0% |
| 中文短文 | 0% | 0% |
| 英文長文，無聲音 | 0% | 1.4%（只有 "three thousand" 轉寫成 "3 000"，非錯誤） |
| 英文長文，`demo_en` | 2.1%（"3 000" 同上，另有 forests→forest） | 1.4%（同上） |

MOSS 無聲音的中文長文，ASR 聽到的第一段和原文明顯不同，要人工聆聽確認是模型改寫還是 ASR 誤聽（`outputs/drama3-compare/LISTEN.md`）。

補充（專案擁有者聆聽後確認 MOSS 的第一段「前面聽不懂、後面才正常」）：同一篇中文長文、不帶聲音，各再用 seed 1–5 生成（`outputs/drama3-compare/seeds/`）。

| | MOSS-TTS | Drama 3 |
|---|---|---|
| 全文 CER | 7.1–24.7%（5 個都出錯） | 5 個都是 0% |
| 第一段 CER | 13.5–48.1% | 0% |

MOSS 的錯誤都集中在第一段，也就是還沒有參考音色、單獨生成的那一段（例如 seed 2 開頭變成「百人無餘。歐耶！」）。為了排除 `[pause 1s]` 的影響，把第一段單獨送出、有無 `[pause 1s]` 各跑 seed 1–3：CER 分別是 11.5–27.9% 與 7.7–27.9%，所以和停頓標記無關，是 MOSS 在沒有參考音色時的模型問題。帶聲音時，MOSS 的 CER 是 0%。

音色相似度（ECAPA，整個檔案與參考錄音的 cosine，每種只有一個樣本）：中文 `rw_teacher` MOSS 0.908、Drama 3 0.892；英文 `demo_en` MOSS 0.723、Drama 3 0.614。這台機器上 MOSS 略高，和選擇 Drama 3 時參考的公開評測（Drama 3 SIM 0.803、MOSS 0.735）方向相反；樣本太少，`rw_teacher` 的參考錄音本身是否由 MOSS 生成也未知，不能當結論，以聆聽為準。

### 驗收

- 單元測試：269 個通過（新增 `tests/test_fish_drama3.py` 33 個，假 audio.cpp 伺服器 `tests/fake_audiocpp_server.py`）。
- `scripts/drama3_run.sh outputs/drama3-accept/run2 rw_teacher demo_en`（依審查修正後的程式，服務重啟後）：21 項中 20 項通過。CLI 的 `language`（`unsupported_parameter`）、`<|speaker:0|>`（`unsupported_markup`）、逐字稿規則（`transcript_required`、`skipped_models`、`incompatible_voice`）；`tests/data` 的中英文長文有無聲音四種（125.8–169.9 秒音訊，各 7–8 段，沒有重試、切分或 `warnings`，44.1 kHz 單聲道）；MCP 四種（`scripts/drama3_mcp_stdio.py`）。未通過的一項是腳本本身的錯誤：當作 context 參考的最長一段是 30.3 秒，超過註冊聲音的 30 秒上限（`invalid_audio`）；已改為取不超過 29.5 秒的最長一段。
- context 最壞情況（另外手動執行）：28.3 秒的參考錄音加逐字稿，一段估計 29.2 秒的英文，生成 38.4 秒、一段、沒有截斷或錯誤（`context_length` 4096 足夠）。
- 預設模型的回歸：`scripts/step3_run.sh`（CLI 與 MCP，MOSS，從 Drama 3 切換過去）：ALL PASS（21 項，48 kHz 立體聲）。
- 先前一次未修正版本的 MCP 驗收（`outputs/drama3-accept/mcp`，`rw_teacher`／`demo_en`）同樣四種全部完成；同 `seed` 的長度與 CLI 完全相同。

### 程式碼審查

gpt-6.2-sol（唯讀）一輪，9 項，全部修正並補測試（審查者的沙箱無法執行 pytest；修正本身沒有再送審）：
1. chunked 回應接受負的長度，會在期限之外無限迴圈、卡住整個 GPU 佇列 → 長度必須是十六進位數字，檢查 CRLF 與前進。
2. 回應大小上限擋不住壓縮音訊解碼後的大小 → 先讀標頭（必須是 WAV、44.1 kHz、單聲道、樣本數與 frame 數相符）再解碼。
3. 驗收腳本會刪除目錄裡不相關的 WAV，聲音名稱固定時可能刪掉使用者已有的同名聲音 → 只接受新目錄或腳本自己建的目錄，聲音名稱加唯一後綴，只移除自己註冊成功的。
4. 超長的 `Content-Length` 數字繞過子程序清理 → 長度與標頭大小都有上限，一律轉為 `RuntimeFailure`。
5. 子程序在兩段之間結束時沒有立即回收 → 走同樣的停止與回收路徑。
6. `/health` 讀取狀態時與卸載競爭 → 只讀一次 `proc`。
7. 跨行的 `[pause\n\n1s]` 被當成停頓計算，卻被段落切分拆開送進模型 → `[pause]` 標記限定在同一行。
8. MCP 驗收腳本沒有把 `LOCAL_TTS_URL` 傳給 tts-mcp → 傳入 `LOCAL_TTS_*`。
9. `/v1/models` 的 `sample_rate` 是 null → 語音 adapter 提供 `sample_rate`（MOSS 48000、Drama 3 44100）。

## 接入時遇到的問題

- audio.cpp 的 Linux 發行檔沒有附 CUDA 12 函式庫（cublas、cudart、cufft、nccl），服務的 torch 是 CUDA 13：改用 PyPI 的 nvidia-*-cu12 wheels，鎖在 `workers/fish-drama3/uv.lock`，以 `LD_LIBRARY_PATH` 給伺服器。不需要 nvcc。
- 模型選項只有放在 `request.options` 裡才有作用；放在最外層或拼錯時伺服器不報錯也不套用（`multi_reference_cond` 放錯位置時，輸出與沒有參考時完全相同）。adapter 只送已知的選項。
- audio.cpp 回應帶 `Connection: close`：Python `http.client` 收到後關閉 socket，之後設定逾時會失敗，第一次實機載入因此等滿 600 秒。改成自己的 HTTP/1.1 用戶端（一個期限涵蓋連線、送出與讀取），假伺服器也改為同樣關閉連線，單元測試涵蓋這種情況。
- 長時間執行的伺服器不可持有 `~/.cache/gpu-test.lock`：`asr` 會一直等這把鎖。
- 權重下載：`hf download` 經 xet 時停在 0 B。

## 已知限制

- 授權：Fish Audio Community License（研究與非商業免費；商用只限年營收低於 50 萬美元；不可提供 Hosted Service）。規則要求 Agent 做商業用途的成品前先問使用者。
- 不支援 `language`、拼音、`<|speaker:N|>` 多說話人標記；聲音需要逐字稿。
- 只在這台機器上量測；`cpu_expert_layers` 40 需要約 18 GiB 以上的空閒 RAM。

## 預設模型的決定

專案擁有者聆聽後同意（2026-11-28；沒有商用用途），把 `config/models.yaml` 的 `default` 由 `moss-tts-local-v1.5` 改為 `fish-drama3`。依據：MOSS 不帶聲音時，第一段每次都唸錯，而 Agent 預設不帶聲音；Drama 3 在所有組合的 ASR 比對都正確。代價：有聲音的長文約慢一倍；沒有拼音修正；執行時要多約 18 GiB 的 RAM。

跟著改的地方：
- narration skill：預設不傳 `language`；需要拼音、使用者指定，或 Drama 3 未安裝時改用 MOSS，並傳 `language` 與 `voice`；註冊聲音一律附逐字稿。
- `incompatible_voice`：缺逐字稿時，訊息會說明補救方式。
- README 的安裝步驟：加入 `install_fish_drama3.sh`。
- 測試設定固定以 MOSS 為預設：`tests/fakes.py` 的 `models_yaml()`，測試透過假 MOSS adapter 驅動引擎。
- MOSS 的實測腳本（第 2、3 步、`clips_bench.py`）明確指定 MOSS。
- `sfx_smoke.py` 只在預設模型接受 `language` 時才傳。
- `drama3_run.sh` 與 `drama3_mcp_stdio.py` 加測不指定模型的路徑。

改預設後的驗收（服務重啟後）：
- 單元測試 269 個全部通過。
- `scripts/drama3_run.sh outputs/drama3-accept/run3-default rw_teacher demo_en`：全部通過，包括新增的不指定模型（輸出 `fish-drama3`、44.1 kHz 單聲道）與不指定模型時傳 `language`（`unsupported_parameter`）兩項；MCP 也通過。
- `scripts/step3_run.sh`（明確指定 MOSS）：ALL PASS，48 kHz 立體聲。
