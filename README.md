# Anomaly Detection Demo

以 LOF 和 Isolation Forest 為主，透過合成情境、信用卡詐欺資料與門檻實驗比較異常偵測方法。E 的信用卡實驗、共用函式和結果已放在本 repo，00、01、03 為 B、F 的整合檔案。

## 環境

使用 Python 3.11。信用卡實驗以 CPU 執行，用到的套件版本記在 `requirements.txt`。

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
| `00_figures.ipynb`（B） | `B_anomaly_types.png`、`B_knn_density_fail.png`、`B_lof_reach_dist.png`、`B_iforest_splits.png`、`B_iforest_pathlen.png` | 估計 1 分鐘內 |
| `01_synthetic.ipynb`（F） | `F_scenario_grid.png`、`F_scenario_grid_all.png`、`F_scenario_metrics.csv` | 估計 1–3 分鐘 |
| `02_creditcard.ipynb`（E） | `E_results_table.csv`、`E_roc_pr_curves.png`、`E_iforest_test_scores.csv` | 這台電腦約 2–3 分鐘 |
| `03_threshold.ipynb`（F） | `F_threshold_table.csv`、`F_threshold_curve.png` | 估計 10 秒內 |

`make_scenario(i)` 已合併。待 00、01、03 的 Notebook 與圖表收齊後，可以按表重現完整 demo。03 讀取 02 輸出的 `E_iforest_test_scores.csv`，欄位為 `y_true,score`，`y_true=1` 是詐欺，分數越高越異常。

### 重現 02 的命令列用法

從根目錄執行下列命令。macOS 或 Linux 將 Python 路徑換成 `.venv/bin/python`。

```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1500 notebooks/02_creditcard.ipynb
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

信用卡 Notebook 第 7 節整理了調參結果。原訓練集內的三折分層驗證比較 8 個 `k` 值，依平均 AP 選出 `k=200`，再用原本的完整測試集評估。這組設定的測試 AP 為 0.4949，前 100 筆警報命中 64 筆。主結果表和 `get_methods()` 的共同設定採原定的 `k=20`。

下列命令可單獨重現補充實驗，輸出 [各折驗證與測試結果](figures/E_lof_tuning.csv)。macOS 或 Linux 將 Python 路徑換成 `.venv/bin/python`。

```powershell
.\.venv\Scripts\python.exe -m scripts.lof_tuning
```
