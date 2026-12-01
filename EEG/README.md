# XDF EEG pipeline
Your files are XDF, not EDF. Put Subject1.xdf ... Subject15.xdf in `Data/raw`.
The XDF must contain both the EEG stream and `StressMarkers` marker stream from the recording.
The script labels 100→110 as baseline (0) and 120→130 as horror stimulus (1). These are phase labels, not proof of physiological stress.
Install: `python3 -m pip install -r requirements.txt`
Preprocess: `python3 prepare_xdf_dataset.py --xdf-dir Data/raw --logs-dir Data/logs --out-dir processed`
Export window metadata: `python3 export_windows_csv.py --processed-dir processed --out windows.csv`
Train CNN-LSTM with leave-one-subject-out evaluation: `python3 train_cnn_lstm_loso.py --data-dir processed --out-dir results_cnn_lstm_loso --epochs 15 --batch-size 32 --seed 42`
Training batches are sampled evenly across represented classes and subjects to limit the effect of class imbalance and long recordings. The results include balanced accuracy and a majority-class baseline; high raw accuracy alone can be misleading when most windows belong to one class. Interpret labels as 0=non-stress and 1=stress only when verified from the dataset protocol. The current XDF preprocessing labels baseline and stimulus phases, which alone does not establish stress/non-stress labels.
If XDF has no marker stream, preprocessing stops rather than guessing event timing. Full LOSO may exceed 2–3 hours on a CPU Mac.
