# llm-grpo-math-reasoning：用 GRPO 強化學習訓練小型 LLM 做數學推理

> Teaching a small LLM to reason about grade-school math with GRPO — reinforcement learning from verifiable rewards (SFT cold start → GRPO, DeepSeek-R1 style).

[![CI](https://github.com/Ninepin123/llm-grpo-math-reasoning/actions/workflows/ci.yml/badge.svg)](https://github.com/Ninepin123/llm-grpo-math-reasoning/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## 重點成果

| | |
|---|---|
| 任務 | GSM8K 小學數學應用題：先在 `<think>` 內推理，再於 `<answer>` 內給出可自動驗證的數字 |
| 方法 | 仿 DeepSeek-R1 三階段：base → **SFT 冷啟動** → **GRPO**（可驗證獎勵的強化學習，不需獎勵模型） |
| 模型 | Qwen2.5-0.5B-Instruct + LoRA（只訓練 1.75% 參數），一張 **4 GB** 筆電 GPU 跑完 |
| 結果 | 依指定格式作答的正確率（strict）**1.8% → 36.8%**；格式遵循 0% → **100%**；平均輸出長度 230 → **97 tokens** |
| 誠實結論 | 不看格式的純數學正確率：base 36.4%、SFT 33.2%、GRPO **36.8%**——GRPO 救回了 SFT 掉的 3.2 個百分點，但相對 base 沒有顯著進步（0.5B 模型、250 步 RL 的上限，見下方分析） |

**我做了什麼**：完整的 SFT → GRPO 管線（TRL `SFTTrainer` / `GRPOTrainer` + LoRA，從 merged SFT 模型接續 RL）、三個純 Python 規則獎勵函式（正確性 / 格式 / 數字可解析，有單元測試）、嚴格與寬鬆兩種答案抽取的評估、逐題翻轉分析與 McNemar 檢定，以及 Gradio 對照 demo。過程中發現「直接從 base 做 RL 幾乎拿不到獎勵」，因此加入 SFT 冷啟動並用實驗結果說明這個設計的必要性。

一個以 [GRPO](https://huggingface.co/docs/trl/main/grpo_trainer)（Group Relative Policy Optimization，DeepSeek-R1 所採用的強化學習方法）微調小型 LLM、使其在小學數學（GSM8K）上產生可驗證推理的完整專案。專案採三階段流程：先以 SFT（監督式微調）冷啟動教會模型輸出格式，再以 GRPO 強化學習提升正確率，並將 **base model / SFT / GRPO** 三個變體放在同一份測試集上比較。

## 專案目標

- 示範 **RL with verifiable rewards**：不需要獎勵模型，直接用規則（答案是否正確、格式是否符合 `<think>…</think><answer>…</answer>`）當作獎勵。
- 在消費級硬體（4 GB VRAM 的 RTX 3050 Ti 筆電）上跑完整流程，並提供 Kaggle T4 16 GB 的放大設定。
- 產生可直接放進作品集的實驗報告：`reports/<run>/results.md`、指標 JSON、損失／獎勵曲線與預測樣本。

## 架構

```mermaid
flowchart TD
    A[GSM8K train split] -->|"strip <<...>> / 取 #### 後數字"| B[SFT 資料<br/>prompt-completion]
    A -->|只留題目 + 標準答案| C[GRPO 資料<br/>prompt + gold answer]
    T[test split 前 N 題] --> E[批次貪婪解碼評測]

    M[Qwen2.5-0.5B/1.5B-Instruct<br/>base model] --> S[SFTTrainer + LoRA<br/>completion-only loss]
    S -->|adapter| S2[SFT 模型]
    M --> G0{"grpo.init_from<br/>(設定檔皆為 sft)"}
    G0 -->|base| G1[GRPO 起點 = base]
    S2 -->|merge adapter| G2[GRPO 起點 = merged SFT]
    G1 --> G[GRPOTrainer + LoRA<br/>num_generations 取樣 / 群組相對優勢]
    G2 --> G
    C --> G
    R[獎勵函式（純規則）<br/>correctness 1.0<br/>format 0.2<br/>numeric 0.1] --> G
    G -->|adapter| P[GRPO 模型]

    M --> E
    S2 --> E
    P --> E
    E --> RPT["reports/&lt;run&gt;/results.md<br/>accuracy / format / parse rate / tokens"]
```

## 資料集

[openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)（config `main`）：

| Split | 筆數 | 欄位 |
|---|---|---|
| `train` | 7,473 | `question`、`answer`（含 `<<...>>` 計算機註記，結尾為 `#### <數字>`） |
| `test` | 1,319 | 同上 |

- SFT：以 seed 固定的洗牌取前 `sft.n_train` 筆，把專家解法改寫成 `<think>推理</think><answer>數字</answer>` 的監督目標。
- GRPO：同樣取 `grpo.n_train` 筆，只保留題目與正確答案（`answer` 欄位會由 TRL 傳入獎勵函式）。
- 評測：取 `test` split **前** `eval.n_test` 題（不洗牌），批次貪婪（greedy）解碼。

## 方法

三階段訓練流程（與 DeepSeek-R1 的「cold start + RL」同一精神）：**base → SFT 冷啟動 → GRPO**。

1. **Prompt（單一來源 `data.build_messages`）**：system 訊息要求模型先在 `<think></think>` 內逐步推理，再於 `<answer></answer>` 內只給最終數字。
2. **SFT 冷啟動**：TRL `SFTTrainer` + LoRA（`target_modules="all-linear"`），completion-only loss。base model 雖有基礎解題能力，卻常以 `\boxed{…}` 或句尾數字作答、不理會 `<answer>` 格式；SFT 先教會它題目要求的輸出格式與解題風格。
3. **GRPO（RL with verifiable rewards）**：`grpo.init_from: sft` — 從 merged SFT 模型出發再掛一層新的 LoRA。若直接從 base 做 RL，模型幾乎拿不到 correctness/format 獎勵（獎勵嚴格要求 `<answer>` 標籤，沒有標籤就沒有學習訊號），所以需要 SFT 先冷啟動。每個 prompt 取樣 `num_generations` 個完成，以三個純 Python 獎勵函式評分：
   - `correctness_reward = 1.0`：`<answer>` 內數字與標準答案相等（容差 1e-6）。
   - `format_reward = 0.2`：整段輸出完全符合 `<think>…</think><answer>…</answer>` 格式。
   - `numeric_answer_reward = 0.1`：答案可解析為數字（部分分數）。
   權重由 `grpo.reward_weights` 控制；KL 係數 `beta` 對 merged SFT 起點做約束（LoRA 模式下 TRL 以關閉 adapter 的方式取得參考模型，不需額外顯存）。
4. **評測**：三個變體（base / sft / grpo）在同一批測試題上做貪婪解碼，回報兩種正確率與輔助指標：
   - **Accuracy（lenient，主要指標）**：答案從 `<answer>` 標籤、最後一個 `\boxed{…}` 或文中最後一個數字抽取——衡量數學能力本身、不受格式影響（base 模型常寫 `\boxed{}`）。
   - **Strict accuracy**：堅持只認 `<answer>` 標籤（prompt 所要求、GRPO 獎勵所強制的格式）——同時反映格式遵循與正確性。
   - 另回報 format compliance、answer parse rate（strict）與平均完成 token 數。

## 儲存庫結構

```text
llm-grpo-math-reasoning/
├── app/
│   └── app.py                  # Gradio demo（base / SFT / GRPO 對照）
├── configs/
│   ├── smoke.yaml              # 數分鐘的管線煙霧測試（4 GB 筆電）
│   ├── local.yaml              # 正式跑（RTX 3050 Ti 4 GB，訓練約 2 小時）
│   └── kaggle.yaml             # 放大到 Kaggle T4 16 GB（Qwen2.5-1.5B）
├── notebooks/
│   └── kaggle_runner.ipynb     # Kaggle 一鍵執行器
├── scripts/
│   └── generate_kaggle_notebook.py
├── src/grpo_math/
│   ├── config.py               # dataclass + YAML 載入與驗證（含 GRPO batch 整除檢查）
│   ├── data.py                 # GSM8K 解析、prompt 建構、資料列產生
│   ├── rewards.py              # 純 Python 規則獎勵（TRL GRPO reward funcs）
│   ├── modeling.py             # 模型 / tokenizer 載入、adapter 合併、dtype 自動選擇
│   ├── train_sft.py            # SFTTrainer + LoRA
│   ├── train_grpo.py           # GRPOTrainer + LoRA
│   ├── evaluate.py             # 批次貪婪評測與指標
│   ├── report.py               # results.md 與圖表
│   ├── plotting.py             # 共用 matplotlib 樣式（Agg）
│   └── pipeline.py             # 端到端編排器（--steps / --force）
├── tests/                      # 離線、CPU、無下載的 pytest
├── conftest.py                 # 未安裝套件時讓 pytest 找得到 src/
├── pyproject.toml              # 打包設定、ruff 與 pytest 設定
└── reports/<run>/              # 小型可提交成果（指標、圖、results.md）
```

大型產物（adapter、merged model、完整預測、資料快取）寫入 `outputs/<run>/`（git 忽略）。

## 如何執行

### 前置需求

- Python 3.10+（開發環境為 3.12）
- NVIDIA GPU（4 GB 即可跑 `local.yaml`；`kaggle.yaml` 需 16 GB）
- dtype 自動選擇：GPU 支援 bf16 用 bf16（Ampere 以上），否則 fp16（T4），CPU 則 float32

### Windows（PowerShell）

```powershell
git clone https://github.com/Ninepin123/llm-grpo-math-reasoning.git
cd llm-grpo-math-reasoning

python -m venv .venv
.venv\Scripts\Activate.ps1
# 先裝符合你 CUDA 版本的 torch，再裝本專案（不釘選 CUDA 版本）
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"

# 1) 煙霧測試（數分鐘，驗證整條管線）
python -m grpo_math.pipeline --config configs/smoke.yaml

# 2) 正式跑（4 GB 筆電上訓練約 2 小時 10 分；可斷點續跑，已有輸出的步驟會自動跳過）
python -m grpo_math.pipeline --config configs/local.yaml

# 只跑部分步驟 / 重跑
python -m grpo_math.pipeline --config configs/local.yaml --steps data,eval_base
python -m grpo_math.pipeline --config configs/local.yaml --steps eval_grpo,report --force
```

單獨執行某一步（皆有 argparse CLI）：

```powershell
python -m grpo_math.train_sft  --config configs/local.yaml
python -m grpo_math.train_grpo --config configs/local.yaml
python -m grpo_math.evaluate   --config configs/local.yaml --variant grpo
python -m grpo_math.report     --config configs/local.yaml
```

測試與 lint：

```powershell
python -m ruff check .
python -m pytest -q
```

Gradio demo（訓練完成後）：

```powershell
pip install -e ".[app]"
python app\app.py --config configs/local.yaml
```

### Kaggle

1. 開啟 `notebooks/kaggle_runner.ipynb`（或將其上傳到 Kaggle Notebooks）。
2. 在 *Settings → Accelerator* 選 **GPU T4 x2**。
3. 逐格執行：克隆儲存庫 → `pip install -e .` → `python -m grpo_math.pipeline --config configs/kaggle.yaml`。
4. 最後一格會直接顯示 `reports/kaggle-qwen2.5-1.5b/results.md`。

## 實驗結果

以下數字來自 `configs/local.yaml` 在 RTX 3050 Ti（4 GB）上的實際執行：Qwen2.5-0.5B-Instruct，SFT 用 2,000 題、GRPO 跑 250 步（約 1,000 題、每題取樣 4 個答案），在 GSM8K **測試集前 500 題**上以貪婪解碼評估（最多 512 個新 token）。
完整報告見 [`reports/local-qwen2.5-0.5b/results.md`](reports/local-qwen2.5-0.5b/results.md)。

| 指標 | base | SFT | GRPO（SFT 之後） |
|---|---:|---:|---:|
| **Strict accuracy**（必須用 `<answer>` 標籤作答且正確） | 1.8% | 33.2% | **36.8%** |
| Accuracy（lenient：`<answer>` / `\boxed{}` / 最後一個數字都算） | 36.4% | 33.2% | **36.8%** |
| 格式遵循率（`<think>…</think><answer>…</answer>`） | 0.0% | 99.8% | **100.0%** |
| 平均輸出長度 | 230 tokens | 93 tokens | 97 tokens |

![accuracy](reports/local-qwen2.5-0.5b/accuracy_comparison.png)

| 訓練成本 | SFT | GRPO |
|---|---|---|
| 可訓練參數（LoRA r=16，所有線性層） | 8.8 M（1.75%） | 8.8 M（1.75%） |
| 訓練時間 | 12.5 分鐘 | 116 分鐘（250 步） |
| 峰值 GPU 記憶體（allocated） | 3.09 GB | 5.52 GB\* |

\* 超過 4 GB 實體顯存的部分由 Windows 驅動以共享系統記憶體補足，這也是 GRPO 在筆電上偏慢的主因；Kaggle T4（16 GB）不會有這個問題。

### 分析：每個階段各自貢獻了什麼？

**1. base model 會解題，但不照規定格式作答。** 500 題中有 306 題用 `\boxed{}` 作答、93 題只在句尾寫數字，只有 101 題用了題目要求的 `<answer>` 標籤，因此 strict accuracy 只有 1.8%。這也說明了為什麼不能直接從 base 做 GRPO：獎勵函式只認 `<answer>` 標籤，幾乎所有取樣都拿 0 分，群組內沒有獎勵差異就沒有學習訊號。

**2. SFT 冷啟動教會了格式，但付出約 3 個百分點的正確率。** 格式遵循率 0% → 99.8%，輸出長度也從 230 縮到 93 tokens（GSM8K 參考解法很精簡）。代價是不看格式的正確率從 36.4% 降到 33.2%——逐題比對，SFT 修正了 76 題、弄壞了 92 題。一個合理的解釋是精簡的參考解法讓 0.5B 模型少了逐步計算的空間（這是推測，未另做實驗驗證）。

**3. GRPO 用可驗證獎勵把正確率拉回來。** 從 SFT 出發，GRPO 修正 54 題、弄壞 36 題，淨 +18 題（33.2% → 36.8%；McNemar 精確檢定 p = 0.07，接近但未達 0.05 顯著水準）。訓練過程中，取樣答案（temperature 0.9）的平均正確率獎勵從前 50 步的 0.30 升到最後 50 步的 0.41；KL 散度從 0.002 逐步升到約 0.012 後持平，模型沒有偏離 SFT 參考模型太遠。

![grpo curves](reports/local-qwen2.5-0.5b/grpo_curves.png)

**4. 誠實的結論。** 以「不看格式的純數學正確率」來說，最終模型（36.8%）和 base（36.4%）沒有顯著差異（逐題 86 修正 / 84 弄壞，p = 0.94；500 題的 95% 信賴區間約 ±4.2 個百分點）。這個 run 真正達成的是：**在不損失數學能力的前提下，讓輸出變成固定格式、可自動驗證，而且長度不到一半**；而「用 RL 讓小模型解題能力超越 base」在 0.5B、250 步的規模下還沒有發生。

**限制與下一步：**

- 每題只取樣 4 個答案時，約 43% 的群組「全對或全錯」，群組相對優勢為 0、不產生梯度——一半的運算沒有學到東西。`configs/kaggle.yaml` 把取樣數提高到 8、步數提高到 1,000，並換成 Qwen2.5-1.5B（**尚未執行**，需要 Kaggle T4）。
- 評估只用測試集前 500 題、貪婪解碼；沒有做多次取樣（pass@k / majority voting）。
- 只做了一次 run，沒有多個隨機種子的變異數估計。
