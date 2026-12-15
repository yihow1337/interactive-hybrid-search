# Interactive Hybrid Search System with Relevance Feedback and Search-Result Clustering

資訊檢索（Information Retrieval）期末專案 — Option 1（系統專案）
國立臺北科技大學 資訊工程系，2026 年秋季

| 組員 | 學號 | 分工 |
|---|---|---|
| 邱翊豪 | 112590044 | 後端、混合檢索、神經重排序、Rocchio 相關回饋、評估 |
| 林維信 | 112590011 | 查詢擴展、分群與視覺化、React 介面、測試資料 |
| 陳冠宇 | 112590025 | 投影片與講稿、demo 影片 |
| 廖威昌 | 112590031 | 系統測試、評估結果整理、文件（README） |

本專案把作業（HW#1–#3）的檢索系統原型擴充成一個互動式搜尋系統：**沿用作業的倒排索引與 BM25 排序核心**，
在其上加入 proposal 承諾的五項功能，並以 Web 介面（FastAPI + React）呈現。

| # | 功能 | 作法 | 主要程式 |
|---|---|---|---|
| 1 | 混合檢索 | 作業索引上的 BM25 ＋ BGE-M3 向量檢索（FAISS），以 Reciprocal Rank Fusion 融合 | `backend/pipeline.py`, `backend/fusion.py`, `backend/corpus.py` |
| 2 | 神經重排序 | BGE cross-encoder 對融合後前 50 名重新評分 | `backend/models.py`, `backend/snippets.py` |
| 3 | 相關回饋 | 使用者標記相關／不相關，Rocchio 同時更新稀疏與稠密查詢向量後重新搜尋 | `backend/feedback.py` |
| 4 | 查詢擴展 | RM3 擬相關回饋 ＋ 開放權重 LLM 產生的詞，以可點選的建議呈現，由使用者逐一接受或拒絕 | `backend/expansion.py` |
| 5 | 結果分群與視覺化 | 前 100 名以 UMAP + HDBSCAN 分群、c-TF-IDF 命名（BERTopic），提供分組清單與 2-D 主題地圖（Plotly） | `backend/clustering.py`, `frontend/src/components/TopicMap.tsx` |
| ＋ | 片語查詢、拼字校正（proposal 的「若時間允許」項目） | 位置索引的片語比對；k-gram 索引 ＋ 編輯距離 | `backend/ir_core/search.py`, `backend/spell.py` |

### 系統畫面

相關回饋後的結果（NFCorpus 測試查詢；上方是即時指標，右側是擴展詞建議與主題地圖）：

![相關回饋後的搜尋結果](docs/screenshot-feedback.png)

依主題分組的結果、主題地圖（星號是查詢，綠圈是標記為相關的文件）：

![依主題分組](docs/screenshot-topics.png)
![主題地圖](docs/screenshot-topic-map.png)

同一套系統直接開啟作業建好的 ClueWeb09 索引：

![ClueWeb09 作業資料集](docs/screenshot-clueweb09.png)

評估頁：

![評估頁](docs/screenshot-evaluation.png)

---

## 1. 環境需求

| 項目 | 版本／說明 |
|---|---|
| 作業系統 | Windows 11（開發與測試環境） |
| Python | **3.11**（以 3.11.9 開發；PyTorch、FAISS 等套件尚未支援更新的 3.15） |
| Node.js | 20.19 以上或 22.12 以上（Vite 8 的要求；以 26.13 開發），只在建置前端時需要 |
| GPU | 建議有 NVIDIA GPU（以 RTX 2060 6 GB 開發，模型以 fp16 載入）；沒有 GPU 也能執行，但重排序會明顯變慢 |
| Ollama | 選用。LLM 查詢擴展使用 `llama3.2:3b`；沒有安裝時系統其餘功能照常運作，介面會顯示 LLM 無法使用 |
| 磁碟空間 | 模型約 4.6 GB（HuggingFace 快取）、兩個測試集的資料、索引與向量約 100 MB |

## 2. 安裝與執行

以下指令皆在專案根目錄（`D:\proposal`）的 PowerShell 執行。

```powershell
# (1) 建立虛擬環境並安裝套件
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126   # 沒有 GPU 時改用 .../whl/cpu
pip install -r requirements.txt

# (2) 下載兩個神經模型（BGE-M3、BGE reranker，只需一次）
python -m scripts.download_models

# (3) 下載 BEIR 測試集（SciFact、NFCorpus），並用作業的索引程式建立倒排索引
python -m scripts.prepare_data

# (4) 離線計算所有文件的向量並建立 FAISS 索引（RTX 2060 上兩個測試集合計約 2.5 分鐘）
python -m scripts.build_dense

# (5)（選用）LLM 查詢擴展
ollama pull llama3.2:3b

# (6)（選用）把作業建好的 ClueWeb09 索引直接掛進系統，不需重建
python -m scripts.add_homework_index D:\hw\hw3\rag_hw3\index\index.sqlite
python -m scripts.build_dense clueweb09      # 讓這個資料集也能用向量檢索與分群（31,480 頁，RTX 2060 約 14 分鐘）

# (7) 啟動（第一次會自動建置前端），然後開啟 http://127.0.0.1:8000
.\start.bat
```

`start.bat` 只是替 `start.ps1` 包一層（Windows 預設不允許直接執行 `.ps1`），也可以直接雙擊它啟動；
要換連接埠時用 `.\start.bat -Port 8080`。

啟動後模型會在背景載入，頁面右上角的狀態顯示為綠色 `models ready` 時即可使用全部功能
（在此之前 BM25 檢索已經可以使用）。

其他常用指令：

```powershell
python -m pytest tests -q            # 單元測試與 API 測試（24 個）
python -m scripts.evaluate           # 重新產生評估結果 results/evaluation.json / .md
python -m scripts.evaluate --only bm25 bm25+llm --no-feedback   # 另外加入 LLM 擴展的評估（需要 Ollama）
cd frontend; npm run dev             # 前端開發模式（http://127.0.0.1:5173，/api 會轉送到 8000）
```

所有參數集中在 `backend/config.py`，都可以用環境變數 `HS_<名稱>` 覆寫，例如
`$env:HS_DEVICE = "cpu"`、`$env:HS_RERANK_K = "30"`、`$env:HS_LLM_MODEL = "qwen2.5:7b"`。

## 3. 系統架構

```
                     ┌────────────────────────── React 前端 (frontend/) ──────────────────────────┐
                     │ 搜尋列・模式切換・結果清單（標記相關/不相關）・擴展詞建議・主題地圖・評估頁 │
                     └───────────────────────────────────┬────────────────────────────────────────┘
                                                         │  JSON  (/api/search, /api/expand/llm, /api/cluster …)
┌────────────────────────────────────────── FastAPI 後端 (backend/) ─────────────────────────────────────────┐
│  查詢 ─► 解析（片語 / AND / OR ─► 候選文件集合）─► 拼字檢查                                                 │
│                                                                                                            │
│   稀疏：查詢詞 (+ 使用者接受的擴展詞) ─► [Rocchio] ─► BM25（作業的倒排索引）─► 前 100 名 ┐                 │
│                                                                                           ├► RRF ─► 前 100 │
│   稠密：BGE-M3 查詢向量 ───────────────► [Rocchio] ─► FAISS（離線算好的文件向量）─► 前 100 ┘        │       │
│                                                                                                     ▼       │
│                                                             cross-encoder 重新評分前 50 名 ─► 最終排序      │
│                                                                                                     │       │
│        RM3 擴展詞建議 ◄── 前 10 名 ───────────────────────────────────────────────────────────────┤       │
│        LLM 擴展詞建議 ◄── 查詢文字（Ollama，非同步，不擋住搜尋結果）                                │       │
│        分群 + 主題地圖 ◄── 前 100 名的文件向量（UMAP + HDBSCAN + c-TF-IDF，另一個請求）─────────────┘       │
└────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **後端是無狀態的**：每次請求都帶著完整的查詢狀態（查詢字串、模式、接受的擴展詞、標記的文件、Rocchio 權重），
  所以「回饋後再搜尋」只是同一個 `/api/search` 再呼叫一次，評估程式也直接呼叫同一個 `pipeline.retrieve()`，
  評估到的就是展示的那個系統，而不是另外重寫的版本。
- **搜尋、LLM 擴展、分群是三個獨立請求**：結果清單先出現（數十毫秒到約 1 秒），LLM 建議與主題地圖稍後各自補上。

### 與作業核心的關係

`backend/ir_core/` 是從作業 HW#3 的程式複製過來的檢索核心，索引的磁碟格式完全沒有改變
（SQLite：`terms` / `docs` / `chunks` / `meta` 四個表，postings 為 zlib 壓縮的 uint32 陣列，含詞位置），
因此作業建好的 `index.sqlite` 可以直接被本系統開啟（見上面的步驟 6）。

| 檔案 | 來源 | 為期末專案做的修改 |
|---|---|---|
| `text_processing.py` | HW#1 斷詞器（case folding、stopwords、Porter stemming） | 無 |
| `index_builder.py` | HW#1 `build_index.py` | 輸入從 WARC 檔改為一般的文件串流（`SourceDocument`），其餘相同 |
| `search.py` | HW#2/#3 `search.py`（BM25、TF-IDF、Boolean、片語查詢） | `rank()` 可接受**帶權重的查詢**（Rocchio、擴展詞需要）；新增 `parse()` 把片語／Boolean 條件轉成候選文件集合，讓向量檢索也能套用同一個過濾條件；新增文件的詞頻向量（forward view）供 Rocchio 與 RM3 使用 |

## 4. 各功能的設計

### 4.1 混合檢索（BM25 + Dense + RRF）

- **稀疏**：作業的 BM25（k1 = 1.2、b = 0.75），取前 100 名。
- **稠密**：文件以 `title + 內文` 用 **BGE-M3**（1024 維，最多 512 tokens）離線編碼並正規化，存成 `embeddings.npy`
  與 FAISS `IndexFlatIP`（內積 = cosine）。查詢時只需要編碼查詢本身（約 20 ms），取前 100 名。
  文件數只有數千到數萬，所以用精確搜尋（Flat），不需要近似索引。
- **融合**：Reciprocal Rank Fusion，`score(d) = Σ 1 / (60 + rank_i(d))`。RRF 只看名次，不需要把 BM25 分數與
  cosine 分數調到同一個尺度，也不需要訓練。
- 介面可以切換 BM25／Dense／Hybrid 三種模式，每筆結果都顯示它在各階段的名次與分數（`BM25 #3`、`Dense #17`、
  `RRF 0.0294`、`Cross-encoder 0.430`），可以直接看出一份文件是被哪一路找到的。
- 片語與 Boolean 查詢（`"new york" AND hotels`）先由位置索引算出候選文件集合，兩路檢索都只在候選集合內排序。

### 4.2 神經重排序（Cross-encoder）

- 模型：**BAAI/bge-reranker-v2-m3**，對融合後的**前 50 名**逐一計算 (查詢, 文件) 的相關分數（sigmoid 後 0–1），
  第 51 名之後維持原順序。
- 文件太長時（網頁），送進模型的不是開頭 512 tokens，而是「標題 ＋ 查詢詞 idf 加權密度最高的一段」
  （`snippets.passage_for_rerank`）。
- 每筆結果顯示重排序讓它上升或下降了幾名（`▲ 3 by re-ranking`）。

### 4.3 相關回饋（Rocchio）

使用者在結果上按 `✓ Relevant` 或 `✕ Not relevant`，再按「Search again with feedback」。兩個查詢向量都依 Rocchio 更新：

```
q' = α·q + β·(相關文件向量的平均) − γ·(不相關文件向量的平均)        預設 α = 1, β = 0.75, γ = 0.15
```

- **稀疏向量**：文件向量是作業 HW#2 的 TF-IDF 權重 `(1 + log10 tf) · log10(N / df)`，正規化為單位長度；
  更新後負權重的詞捨棄，結果直接當作 BM25 的查詢詞權重。
- **稠密向量**：直接在 BGE-M3 的向量空間計算，更新後重新正規化，再用它查 FAISS。
- 標記為不相關的文件會從結果中隱藏；主題地圖上以箭頭畫出查詢向量被回饋「移動」到哪裡。
- 介面的「Sparse query vector」面板會列出實際送去檢索的每個詞與權重，並區分來源（原查詢／接受的擴展詞／回饋加入的詞），
  α、β、γ 可以在介面上調整。
- **回饋後的最終排序**：cross-encoder 只看得到原始查詢文字，看不到使用者的判斷。若回饋後仍完全照 cross-encoder
  的分數排序，回饋的效果幾乎會被抹掉（見第 6 節的消融實驗）。因此回饋後前 50 名的順序是
  `RRF(cross-encoder 名次, 4 × Rocchio 檢索名次)`。

### 4.4 查詢擴展（RM3 + LLM）

擴展詞**不會自動加入查詢**，而是顯示為可點選的建議，點一下加入、再點一下移除，每次變動都會重新搜尋。

- **RM3**：以目前結果的前 10 名估計 relevance model，`P(w|R) ∝ Σ_d P(w|d) · score(d)`，取機率最高的 10 個詞。
  建議以文件中實際出現的字形顯示（而不是 stem），旁邊的數字是相對權重。
- **LLM**：把查詢交給本機 Ollama 上的開放權重模型（預設 `llama3.2:3b`），要求以 JSON schema 回傳最多 8 個相關詞或片語
  （temperature 0、固定 seed，結果可重現）。這個請求與搜尋分開，不會拖慢結果清單。
- 兩種來源都會過濾：詞必須真的出現在資料集中，而且不能出現在超過 10% 的文件裡
  （例如醫學資料集中的 "disease"、"study"，加入後幾乎不改變排序，只會稀釋查詢）。

### 4.5 結果分群與主題地圖

- 對**前 100 名**的文件，直接使用離線算好的 BGE-M3 向量（不需要重新編碼）：
  UMAP 降到 5 維 → HDBSCAN 分群（最小群大小 5）→ **c-TF-IDF** 取每一群最具代表性的詞（unigram + bigram）作為標籤
  （BERTopic，傳入預先算好的向量）。
- 標籤會排除查詢本身的詞（每一筆結果都符合查詢，這些詞無法區分各群）以及出現在超過 10% 文件中的常見詞。
- HDBSCAN 判為離群的文件，如果與某一群中心的相似度不低於該群最不典型的成員，就併入該群；其餘標為 `Unclustered`。
- 地圖最多以顏色 ＋ 標記形狀區分 8 群（顏色通過色覺辨識度檢查，形狀提供第二種編碼），超過的併入 `Unclustered`。
- 另外用 UMAP 降到 2 維畫出**主題地圖**：一點是一份文件，查詢本身是星號，回饋後的查詢是第二個星號加箭頭，
  標記為相關的文件有綠色圓圈。點地圖上的點會跳到該文件，點圖例可以只看某一群；「By topic」檢視則把結果依群組列出。

### 4.6 片語查詢與拼字校正

- **片語查詢**：沿用作業的位置索引，`"myocardial infarction"` 只會找到兩個詞相鄰出現的文件，可與 `AND`／`OR` 混用。
- **拼字校正**：建索引時另外記錄資料集中出現過的原始字形與文件頻率（`vocab.tsv`）。查詢詞在索引中找不到
  （或極為罕見而有常見得多的相近詞）時，用 bigram 索引找候選字，再以 Damerau-Levenshtein 編輯距離與文件頻率挑選，
  在搜尋列下方顯示「Did you mean …?」，由使用者決定是否採用。

## 5. Proposal 中兩個挑戰的處理

**(1) Query drift（擴展與回饋讓查詢偏離原意）**

- 原查詢詞永遠保留，而且權重最高：擴展詞的權重上限是 0.95（原查詢詞為 1），LLM 詞固定 0.5，
  Rocchio 新加入的詞權重不會超過原查詢詞中最大的權重。
- 數量有上限：使用者最多接受 10 個擴展詞；Rocchio 最多加入 10 個新詞。
- 由使用者決定：擴展詞需要逐一點選才會生效，隨時可以移除；每次變動的 nDCG@10／AP（測試查詢）都記在
  「Runs for this query」表格裡，偏掉了可以立刻看出來並退回。
- 太一般的詞（文件頻率超過 10%）不會被建議。
- 評估也證實這個設計是必要的：RM3 若**自動**套用，在 SciFact 上反而讓 nDCG@10 下降（見第 6 節）。

**(2) 回應時間**

- 文件向量與 FAISS 索引全部離線建立，查詢時只編碼查詢（約 20 ms）。
- cross-encoder 只處理前 50 名、模型以 fp16 載入，(查詢, 文件) 的分數有快取 — 回饋或切換模式後重新搜尋時，
  已經評過分的文件不必再算。
- 分群只處理前 100 名，直接使用已有的向量，暖機後約 0.3 秒；它與 LLM 擴展都是獨立的請求，不會擋住結果清單。
- 伺服器啟動時在背景預先載入模型並預先編譯 UMAP（numba），避免第一個查詢特別慢。
- 介面在每次搜尋後顯示各階段實際花費的毫秒數。

## 6. 評估

### 6.1 方法

- 資料集：BEIR 的 **SciFact**（5,183 篇論文摘要、300 個測試查詢，每個查詢是一句科學宣稱）與
  **NFCorpus**（3,633 篇醫學摘要、323 個測試查詢，查詢是營養與健康主題的短標題）。
- 指標：nDCG@10、MAP（取前 100 名）、Recall@100，以 `backend/metrics.py` 計算。
- `python -m scripts.evaluate` 直接呼叫 Web API 使用的同一個 `pipeline.retrieve()`，
  排序結果另存為 TREC 格式（`results/runs/*.trec`），可用 `trec_eval` 交叉驗證。
- 顯著性：與 BM25 比較的 paired t-test（`*` p < 0.05、`**` p < 0.01）。
- 以下數字為 2026-12-13 在 RTX 2060 上執行的結果，完整輸出在 `results/evaluation.md`，也顯示在介面的 Evaluation 分頁。

### 6.2 檢索結果

| 系統 | SciFact nDCG@10 | MAP | Recall@100 | NFCorpus nDCG@10 | MAP | Recall@100 | 每查詢耗時 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25（作業索引） | 0.6817 | 0.6356 | 0.9276 | 0.3299 | 0.1470 | 0.2471 | 2–6 ms |
| BM25 + RM3（自動套用） | 0.6400 \*\* | 0.5821 | 0.9203 | 0.3522 \*\* | 0.1744 | 0.3173 | 8–12 ms |
| BM25 + LLM 擴展詞（全部接受） | 0.6925 | 0.6462 | 0.9497 | 0.3481 \* | 0.1643 | 0.3155 | 6–7 ms ＋ LLM 約 1 s |
| Dense（BGE-M3 + FAISS） | 0.6416 \* | 0.5991 | 0.9037 | 0.3165 | 0.1446 | 0.2838 | 20 ms |
| Hybrid（RRF） | 0.7056 | 0.6643 | 0.9470 | 0.3512 \*\* | 0.1641 | 0.2999 | 21–26 ms |
| Hybrid + cross-encoder 重排序 | **0.7450** \*\* | **0.7080** | 0.9470 | 0.3475 \* | 0.1616 | 0.2999 | 約 0.85 s |

作業索引的 BM25 與 BEIR 文獻中的 BM25 基準（SciFact 約 0.67–0.68、NFCorpus 約 0.32–0.33）相符，
表示作業的斷詞、索引與排序核心是正確的，可以作為後續比較的基準。

### 6.3 相關回饋（residual collection）

模擬一輪回饋：把每個系統的前 10 名「給使用者看」，依標準答案標記相關／不相關，Rocchio 更新查詢後重新搜尋。
被標記過的文件理所當然會排到最前面，所以比較之前先把這 10 篇從兩次排序與標準答案中**全部移除**
（residual collection），分數代表的是「找到使用者還沒看過的相關文件」的能力。
「查詢數」是移除後仍有相關文件可找的查詢數量。

| 系統 | SciFact 查詢數 | nDCG@10 回饋前 → 後 | p | NFCorpus 查詢數 | nDCG@10 回饋前 → 後 | p |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 59 | 0.1387 → 0.2437 | 0.009 | 307 | 0.1108 → 0.2045 | < 0.001 |
| Dense | 74 | 0.1362 → 0.1994 | 0.031 | 311 | 0.1238 → 0.2128 | < 0.001 |
| Hybrid（RRF） | 56 | 0.1839 → 0.2639 | 0.024 | 308 | 0.1283 → 0.2304 | < 0.001 |
| Hybrid + 重排序 | 46 | 0.1573 → 0.2517 | 0.062 | 308 | 0.1314 → 0.2440 | < 0.001 |
| Hybrid + 重排序（回饋後只照 cross-encoder 排序） | 46 | 0.1573 → 0.1729 | 0.30 | 308 | 0.1314 → 0.1631 | < 0.001 |

回饋後排序權重的比較（Hybrid + 重排序，residual nDCG@10；`w` 是 4.3 節公式中 Rocchio 名次的權重）：

| w | 0（只照 cross-encoder） | 1 | 2 | **4（採用）** | 8 | 回饋後不重排序 |
|---|---:|---:|---:|---:|---:|---:|
| NFCorpus | 0.1631 | 0.2209 | 0.2367 | 0.2440 | 0.2489 | 0.2490 |
| SciFact | 0.1729 | 0.2347 | 0.2460 | 0.2517 | 0.2356 | 0.2362 |

（可用 `$env:HS_FEEDBACK_RANK_WEIGHT = "8"; python -m scripts.evaluate --tag _w8` 重現其中一欄。）

### 6.4 觀察

1. **混合檢索在兩個資料集上都優於單獨的 BM25 或 Dense**，Recall@100 也提高
   （SciFact 0.928 → 0.947，NFCorpus 0.247 → 0.300）：兩種方法找到的文件不同，融合後互補。
   nDCG@10 的提升在 NFCorpus 達到顯著（p < 0.01），在 SciFact 則未達 0.05 的顯著水準。
2. **重排序在 SciFact 的效果最大**（nDCG@10 0.7056 → 0.7450），但**在 NFCorpus 沒有幫助**（0.3512 → 0.3475）。
   可能的原因是 NFCorpus 的查詢是很短的主題標題，許多相關文件與查詢只有間接關係，
   cross-encoder 逐對判斷時佔不到便宜；代價則是每個查詢多約 0.8 秒。所以介面把重排序做成可以關閉的開關。
3. **RM3 自動擴展是兩面刃**：NFCorpus 上提升（0.3299 → 0.3522，Recall@100 0.247 → 0.317），
   SciFact 上卻明顯下降（0.6817 → 0.6400）。SciFact 的查詢是很具體的一句宣稱、每個查詢平均只有約一篇相關文件，
   前 10 名大多不相關，從中取出的擴展詞把查詢帶偏 — 正是 proposal 提到的 query drift。
   這支持本系統「擴展詞只作為建議、由使用者決定」的設計。
   **LLM 擴展詞**（`llama3.2:3b`，全部接受）則在兩個資料集上都小幅優於 BM25
   （SciFact 0.6817 → 0.6925，未達顯著；NFCorpus 0.3299 → 0.3481，p < 0.05），Recall@100 也提高，
   而且沒有 RM3 在 SciFact 上的副作用：LLM 的詞來自查詢本身的語意，不受第一次檢索結果好壞的影響。
4. **相關回饋在所有系統上都有效**：只看使用者沒看過的文件，NFCorpus 的 nDCG@10 提高 70%–90%（皆 p < 0.001）；
   SciFact 也提高，但因為剩餘相關文件的查詢只有 46–74 個，其中 Hybrid + 重排序的差異未達顯著（p = 0.062）。
5. **回饋必須進到最終排序**：回饋後若只照 cross-encoder 的分數排序，增益大部分消失
   （NFCorpus 0.2440 → 0.1631），因為 cross-encoder 只看原始查詢文字；把 Rocchio 的名次融合進去後才保留下來。
6. **回應時間**：不重排序時整個檢索流程約 25 ms；加上重排序約 0.85 秒（前 50 名、RTX 2060）；
   分群與主題地圖暖機後約 0.3 秒；LLM 擴展約 1–2 秒，但不會擋住結果。

## 7. Demo 流程建議（現場展示）

1. 選 **NFCorpus**，點測試查詢 `Diabetes as a Disease of Fat Toxicity`。因為是測試查詢，頁面會即時顯示 nDCG@10／AP，
   每筆結果也會標出它在標準答案中是否相關。
2. 切換 **BM25 → Dense → Hybrid**，再開關 **Neural re-ranking**，觀察指標、各階段名次與耗時的變化
   （右下角的「Runs for this query」會把每一次都記下來）。
3. 看右側**主題地圖**：結果被分成幾個主題；點圖例只看其中一群，或切到「By topic」檢視。
4. 在前幾筆結果按 `✓ Relevant`／`✕ Not relevant`，按 **Search again with feedback**：
   「Sparse query vector」出現回饋加入的詞，地圖上的查詢星號沿箭頭移向標記的文件。
5. 在 **Query expansion** 點選 RM3 或 LLM 建議的詞，觀察結果與指標的變化；再點一次移除。
6. 輸入打錯的查詢（例如 `diabtes insullin`）看「Did you mean」；輸入 `"insulin resistance" AND obesity` 展示片語與 Boolean。
7. 切到 **ClueWeb09 (homework)**：同一套系統直接開啟作業建好的索引（例如查 `arnold arboretum`、學號特殊 token）。
8. 切到 **Evaluation** 分頁說明整體評估結果。

## 8. 檔案說明

```
backend/
  ir_core/            作業的檢索核心：斷詞、建索引、BM25 / TF-IDF / Boolean / 片語查詢
  config.py           所有參數（可用 HS_* 環境變數覆寫）
  corpus.py           一個資料集：倒排索引 + 文件向量 + FAISS + 測試查詢與相關判斷
  models.py           BGE-M3 編碼器與 cross-encoder（fp16、快取、GPU 鎖）
  fusion.py           Reciprocal Rank Fusion
  feedback.py         Rocchio（稀疏與稠密）
  expansion.py        RM3 與 LLM 查詢擴展
  clustering.py       BERTopic（UMAP + HDBSCAN + c-TF-IDF）分群與 2-D 投影
  spell.py            拼字校正（k-gram 索引 + 編輯距離）
  snippets.py         結果摘要（關鍵詞標示）與送進 cross-encoder 的段落選取
  metrics.py          nDCG@k、MAP、Recall@k
  pipeline.py         檢索流程（API 與評估共用）
  app.py              FastAPI：/api/status, /api/collections, /api/search, /api/expand/llm, /api/cluster, /api/evaluation
frontend/src/
  App.tsx             頁面狀態與流程
  components/         ResultCard、TopicMap（Plotly）、Panels（擴展詞、查詢向量、指標…）、EvaluationView
  theme.tsx           色彩（亮色／暗色各一組通過檢查的 8 色）與標記形狀
scripts/
  download_models.py  下載模型
  prepare_data.py     下載 BEIR 資料集並建立索引
  build_dense.py      離線計算文件向量、建立 FAISS 索引
  add_homework_index.py  把作業的 index.sqlite 註冊成一個資料集
  evaluate.py         評估（產生 results/）
tests/                test_core.py（檢索核心與各演算法）、test_api.py（API）
results/              evaluation.json / evaluation.md / runs/*.trec（TREC 格式的排序結果）
data/                 資料集、索引與向量（由 scripts 產生，不納入版本控制）
docs/                 README 使用的介面截圖
slides/               12/16 報告投影片：presentation.pptx（備忘稿是中文逐字稿）、presentation.pdf、逐字稿.md；
                      英文版：script_en.md、presentation_en_notes.pptx（同一份投影片，備忘稿是英文逐字稿）；
                      demo 影片的旁白稿：demo逐字稿.md、demo_script_en.md（影片檔 *.mp4 不放在這個 repo）
start.bat / start.ps1 啟動腳本
```

## 9. 已知限制

- 資料集與介面文字以英文為主（斷詞器是作業的英文版本：Porter stemming、英文 stopwords）。BGE-M3 本身是多語模型，
  但稀疏檢索這一側不支援中文斷詞。
- 相關回饋後的排序權重（`FEEDBACK_RANK_WEIGHT = 4`）是直接在兩個測試集上比較 0／1／2／4／8 後選的，
  沒有另外切出驗證集，因此第 6 節「Hybrid + re-ranking」的回饋數字略為樂觀；其餘系統的回饋結果不受這個參數影響。
- 回饋的評估是以標準答案模擬使用者（前 10 名全部依判斷標記），真實使用者只會標記其中幾筆，增益會比較小。
- LLM 擴展使用 3B 參數的小模型，建議詞的品質有限；可用 `HS_LLM_MODEL` 換成較大的模型。
- 後端的快取（查詢向量、cross-encoder 分數、LLM 回應）都在記憶體中，重新啟動後會清空。
