# Duplicate apartment listing detection 

## Running

```bat
pip install -r requirements.txt
run_crawl.bat                 :: crawl one day -> data/snapshots
run_pipeline.bat              :: normalize -> extract -> build_index -> score_all -> cluster -> dashboard_data
streamlit run src\app\app.py  :: demo at http://localhost:8501
```

## Results (test split, `reports/classifier_test.csv`)

| Method                | P     | R     | F1    |
| --------------------- | ----- | ----- | ----- |
| md5(body)             | 0.875 | 0.200 | 0.326 |
| Jaccard >= 0.46       | 0.453 | 0.686 | 0.545 |
| LR, text + attr + IE  | 0.667 | 0.657 | 0.662 |
| XGB, text + attr + IE | 0.614 | 0.729 | 0.667 |

Due to limited labelled data, the model's parameters might not converge, leading to overfitting.
