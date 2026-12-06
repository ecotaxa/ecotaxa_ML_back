docker run --rm -v "$PWD":/work -w /work python:3.11-slim bash -c "
  pip install -q 'tensorflow<2.17' 'numpy<2' 'onnx<1.17' 'protobuf<4' tf2onnx onnxruntime scikit-learn &&
  python /work/migrate.py /work/io_ifcb /work/io_flowcam /work/io_flowcam_no_scalebar /work/io_lisst_holo_2026-06 /work/io_UVP5SD-2024-01 /work/io_loki_2024-04 /work/io_uvp6_beta_2022-01-26 /work/io_flowcam_colour_beta_2025-04-28 /work/io_ifcb_crop_18px /work/io_planktoscope_2022-09 /work/io_zoocam_2022-04-06 /work/io_flowcam_macro_2024-04 /work/io_isiis /work/io_UVP5HD-2024-01 /work/io_zooscan
"
