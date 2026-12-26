# Run order (Google Colab, T4 GPU)
Upload sar.py and requirements.txt, then:

    from google.colab import drive; drive.mount('/content/drive')
    !pip install -r requirements.txt
    !wget -q --show-progress -O h.zip "https://zenodo.org/records/5662351/files/heridal_keras_retinanet_voc.zip?download=1"
    !unzip -q h.zip -d raw && rm h.zip
    !python sar.py prepare
    !python sar.py train --project /content/drive/MyDrive/sar

If Colab disconnects, repeat the cells above; training resumes from Drive.
`prepare` must print a few hundred train photos or more. If the counts are near zero, stop and check the folder layout.

    W=/content/drive/MyDrive/sar/yolov8s_tiles/weights/best.pt   (use the path directly in each command)
    !python sar.py eval --split val --weights <W>    # choose the threshold from this
    !python sar.py eval --split test --weights <W>   # report this
    !python sar.py errors --weights <W> --conf <chosen>

Copy best.pt, results.png, the PR curve, results_*.csv, errors/ and val_predictions.jpg into the repo.

## App
    pip install -r requirements.txt
    python app.py                      # http://localhost:7860 , API docs at /docs
    cloudflared tunnel --url http://localhost:7860     # public URL; keep the computer on
    curl -F "file=@photo.jpg" "<URL>/predict?conf=0.15"

## Commit after each real step
data prep, training, evaluation, app, error analysis, README.

## README must include
HERIDAL (CC BY 3.0, Zenodo 5662351), setup, tiling method, mAP@50 and recall/precision table,
error analysis, time per photo, live link.
