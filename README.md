# Anomaly Detection Demo

以 LOF 和 Isolation Forest 為主，透過合成情境、信用卡詐欺資料與門檻實驗比較異常偵測方法。四本 Notebook、B／E／F 的圖表與 CSV 均已整合，包含信用卡主實驗、合成情境、門檻分析與 LOF 補充調參。

## 環境

使用 Python 3.11（本次重現環境為 3.11.13）。實驗以 CPU 執行，套件版本固定在 `requirements.txt`。00、01、03 的中文圖表需要中文字型，Windows 可用 Microsoft JhengHei，macOS 可用 PingFang TC／Heiti TC，Linux 請先安裝 Noto Sans CJK TC。

Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

已裝 uv 的 Windows 環境也可用 `uv venv --python 3.11 --seed` 建立環境。

macOS 或 Linux

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab
```

在 JupyterLab 選擇這個環境的 Python 3 kernel，對每本 notebook 執行 **Restart Kernel and Run All Cells**。

## 資料

1. 開啟 [Kaggle 的 Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)，下載並解壓縮資料。
2. 在 repo 根目錄建立 `data/`，把解壓的 `creditcard.csv` 放到 `data/creditcard.csv`。
3. 原始資料應有 284,807 筆，`Class=1` 有 492 筆。本次使用的 CSV SHA-256 為 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`。

## 執行順序與輸出

完整 demo 依 **00 → 01 → 02 → 03** 執行。單獨重現 E 時，可直接跑 02。圖表和 CSV 寫入 `figures/`。

| Notebook | 輸出 | CPU 時間 |
|---|---|---|
| `00_figures.ipynb`（B） | `B_anomaly_types.png`、`B_knn_density_fail.png`、`B_lof_reach_dist.png`、`B_iforest_splits.png`、`B_iforest_pathlen.png`、`B_taxonomy_map.png`、`B_lineage.png`、`B_few_different.png`、`B_iforest_tree.png`、`B_iforest_swamping.png`、`B_iforest_masking.png` | 估計 1 分鐘內 |
| `01_synthetic.ipynb`（F） | `F_scenario_grid.png`、`F_scenario_grid_all.png`、`F_scenario_metrics.csv` | 估計 1–3 分鐘 |
| `02_creditcard.ipynb`（E） | `E_results_table.csv`、`E_roc_pr_curves.png`、`E_iforest_test_scores.csv` | 本次重跑約 3 分 38 秒 |
| `03_threshold.ipynb`（F） | `F_threshold_table.csv`、`F_threshold_curve.png` | 估計 10 秒內 |

四本 Notebook 均保存執行輸出，可直接檢視或依上表重現完整 demo。00 產生 11 張 B 圖，01 產生兩張合成情境圖與 18 列指標，03 產生五組門檻的結果表與曲線。03 讀取 02 輸出的 `E_iforest_test_scores.csv`，欄位為 `y_true,score`，`y_true=1` 是詐欺，分數越高越異常。

### 完整重現與單獨執行

從根目錄執行下列命令，依序重跑四本並保存輸出。macOS 或 Linux 將 Python 路徑換成 `.venv/bin/python`。單獨重現 E 可只執行 02，03 需要先有 02 的分數 CSV。

```powershell
foreach ($notebook in @("00_figures", "01_synthetic", "02_creditcard", "03_threshold")) {
    .\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1500 "notebooks/$notebook.ipynb"
    if ($LASTEXITCODE -ne 0) { throw "Notebook 執行失敗：$notebook" }
}
```

macOS／Linux：

```bash
for notebook in 00_figures 01_synthetic 02_creditcard 03_threshold; do
  .venv/bin/python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1500 "notebooks/$notebook.ipynb" || exit 1
done
```

先依 Class 分層切分 70% 訓練、30% 測試，固定 `random_state=42`。刪除 Time，Amount 的 scaler 只在訓練集 fit。共用前處理保留 V1–V28，PyOD PCA 則依預設在模型內部做標準化。

從訓練集隨機不放回取 50,000 筆。One-Class SVM 試跑 2,000、5,000、10,000 筆，選 fit 時間 300 秒內的最大值。其餘方法從 50,000 筆開始。fit 加評分超過 600 秒時，將該方法的訓練筆數減半重跑。各方法都評同一份 85,443 筆完整測試集，其中有 148 筆詐欺。表格同步列出訓練筆數、隨機 AP 基準與 fit 加評分實測秒數，耗時會隨硬體與系統負載改變。

## 共用函式

- `get_methods()` 每次回傳新的 PyOD 模型。鍵名為 `k-NN distance`、`LOF`、`Isolation Forest`、`Robust covariance`、`One-Class SVM`、`PCA`。
- `load_creditcard()` 讀取資料，回傳刪除 Time、Class 後的特徵和二元標籤，Amount 仍是原始值。
- `time_fit_score(model, x_train, x_test=None)` 回傳異常分數與 fit 加評分秒數。訓練樣本使用 `decision_scores_`，測試樣本或合成熱圖網格使用 `decision_function(X_new)`。
- `evaluate(y, scores)` 回傳 `roc_auc`、`ap`、`precision_at_n`、`precision_at_100`。AP 是依 recall 增量加權的 precision。n 為評估資料內真實異常筆數，供離線比較。Top-k 邊界同分依原列序取滿名額，ROC-AUC 與 AP 保留原始分數的同分關係。

Robust covariance 的 FastMCD 在這份資料上出現候選協方差行列式的數值警告，Notebook 彙整警告次數，測試分數為有限值。

### 選用 AutoEncoder

`get_methods()` 的預設六種方法不包含 AutoEncoder，`requirements.txt` 也不會安裝 PyTorch。需要額外比較 AutoEncoder 時，先依平台安裝 [PyTorch](https://pytorch.org/get-started/locally/)，再從 `pyod.models.auto_encoder` 匯入 `AutoEncoder` 並個別執行。信用卡結果表採用預設六種方法。

### LOF 重複點檢查

信用卡 Notebook 第 6 節保留相同的測試集，比較去除訓練集完全重複特徵前後的結果。去除 572 筆後，LOF 的 AP 從 0.003649 升至 0.004141。原始訓練樣本的 lrd 都是有限值。

### LOF 鄰居數調參

信用卡 Notebook 第 7 節整理了調參結果。原訓練集內的三折分層驗證比較 8 個 `k` 值，依平均 AP 選出 `k=200`，再用原本的完整測試集評估。這組設定的測試 AP 為 0.4949，前 100 筆警報命中 64 筆。主結果表和 `get_methods()` 的共同設定採原定的 `k=20`。候選值為 20、50、75、100、150、200、300、500，補充程式各折只在訓練折 fit Amount scaler，使用固定種子抽 50,000 筆，依驗證 AP 選參後才評估正式測試集。

下列命令可單獨重現補充實驗，輸出 [各折驗證與測試結果](figures/E_lof_tuning.csv)。macOS 或 Linux 將 Python 路徑換成 `.venv/bin/python`。

```powershell
.\.venv\Scripts\python.exe -m scripts.lof_tuning
```


## 結果檔與判讀

- `figures/E_results_table.csv`：六種方法的訓練筆數、共同測試集筆數／詐欺數、隨機 AP、ROC-AUC、AP、precision@n、precision@100 與 fit 加評分秒數。
- `figures/E_roc_pr_curves.png`：六種方法的 ROC 與 PR 曲線，主實驗 LOF 使用 k=20。
- `figures/E_iforest_test_scores.csv`：85,443 列 `y_true,score`，供 03 的門檻實驗使用。
- `figures/E_lof_tuning.csv`：24 列訓練集內驗證結果與 1 列選定 k=200 的測試結果，由 `scripts/lof_tuning.py` 產生。02 第 7 節是已存結果摘要，重跑 02 不會執行這支補充程式。本次補充調參約 2 分 53 秒，耗時會隨硬體改變。
- `figures/F_scenario_metrics.csv`：三種合成情境乘六種方法，共 18 列 ROC-AUC 與 AP。合成實驗在生成的情境資料上 fit 與評估，用來展示方法特性。
- `figures/F_threshold_table.csv`：epsilon、分位數門檻 tau、警報數、TP、precision、recall、F1、F2，共五組 epsilon。03 使用同一份信用卡測試分數做離線敏感度展示，表中的最佳 F2 用於說明取捨。實際部署門檻應另用驗證資料與稽核預算決定。

AP 使用 `average_precision_score`，不使用 PR 曲線的梯形面積。信用卡共同測試集的隨機 AP 基準為 148 / 85,443 = 0.1732%。precision@n 的 n=148 供離線比較，precision@100 對應固定稽核名額。模型 fit 只收到特徵，標籤用於分層、驗證選參及評估。

## 正式程式交付

`第5組_AnomalyDetection_code.zip` 包含 `notebooks/` 四本已存輸出的 Notebook、`src/`、`scripts/`、`figures/`、`README.md`、`requirements.txt`。原始 `creditcard.csv`、虛擬環境、Git 資料、Jupyter 執行檔及快取均不包含在 ZIP。解壓後先依上方步驟下載資料並安裝環境，再依 00 → 01 → 02 → 03 執行。補充 LOF 調參獨立執行，結果與主實驗分開保留。


### 2026-12-11 重現紀錄

以 Python 3.11.13、requirements.txt 所列相同套件版本、上列 SHA-256 的資料集，在獨立副本依 00 → 01 → 02 → 03 全部重跑成功，約耗時 16、14、218、4 秒。另重跑 `python -m scripts.lof_tuning` 成功，約 173 秒。E 主表（排除耗時欄）、Isolation Forest 全部測試分數、LOF 補充表、F 合成指標、F 門檻表，均與版本庫 CSV 的數值完全一致。原始四本 Notebook 全部程式格均有 execution count，沒有 error 輸出。保留組員已提交的 Notebook 與圖表，不以本次產生的圖片或耗時覆蓋。
