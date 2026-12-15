"""
export_to_onnx.py
Usage:
    python export_to_onnx.py --weights "runs/train/a4_yolov8n/weights/best.pt" --out "models/best.onnx" --imgsz 800 480 --opset 13 --dynamic False --simplify False --test_image "test.jpg"

This script:
  - loads ultralytics YOLO model (.pt)
  - tries to export to ONNX (with/without 'nms' argument depending on API)
  - checks ONNX with onnx.checker
  - prints input/output node names and shapes
  - optionally runs a quick onnxruntime inference on one image to sanity-check outputs
"""
import argparse
import os
import sys
import traceback

def safe_print(s): 
    print(s, flush=True)

def try_export(model, export_kwargs):
    # ultralytics' export API sometimes accepts or rejects certain kwargs (e.g. nms)
    # so we try to call with kwargs, and if it errors about unexpected arg, retry without nms.
    try:
        safe_print(f"> exporting with kwargs: {export_kwargs}")
        path = model.export(**export_kwargs)
        return path
    except Exception as e:
        safe_print("Warning: export with kwargs failed, retrying without 'nms' / unsupported args.")
        # remove keys that may be unsupported and retry
        for key in ("nms", "include_nms", "int8"):
            if key in export_kwargs:
                export_kwargs.pop(key)
        safe_print(f"> retry exporting with kwargs: {export_kwargs}")
        path = model.export(**export_kwargs)
        return path

def inspect_onnx(onnx_path):
    import onnx
    model = onnx.load(onnx_path)
    safe_print("Running onnx.checker.check_model(...)")
    onnx.checker.check_model(model)
    safe_print("ONNX model is syntactically OK.")
    # print input / output info
    safe_print("Inputs:")
    for i in model.graph.input:
        name = i.name
        dims = []
        try:
            for d in i.type.tensor_type.shape.dim:
                if d.dim_value:
                    dims.append(d.dim_value)
                elif d.dim_param:
                    dims.append(d.dim_param)
                else:
                    dims.append("?")
        except Exception:
            dims = ["?"]
        safe_print(f"  {name} : {dims}")
    safe_print("Outputs:")
    for o in model.graph.output:
        name = o.name
        dims = []
        try:
            for d in o.type.tensor_type.shape.dim:
                if d.dim_value:
                    dims.append(d.dim_value)
                elif d.dim_param:
                    dims.append(d.dim_param)
                else:
                    dims.append("?")
        except Exception:
            dims = ["?"]
        safe_print(f"  {name} : {dims}")

def runtime_infer_check(onnx_path, sample_img_path, input_size):
    import onnxruntime as ort
    import numpy as np
    import cv2
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    safe_print("onnxruntime session created with provider CPUExecutionProvider.")
    # show input/output meta
    for inp in sess.get_inputs():
        safe_print(f"ORT input: {inp.name}, shape={inp.shape}, type={inp.type}")
    for out in sess.get_outputs():
        safe_print(f"ORT output: {out.name}, shape={out.shape}, type={out.type}")

    img = cv2.imread(sample_img_path)
    if img is None:
        safe_print("Sample image not found or cannot be read.")
        return
    # letterbox/rescale to input_size: expects (H,W)
    H, W = input_size
    h0, w0 = img.shape[:2]
    r = min(W / w0, H / h0)
    nh, nw = int(h0 * r), int(w0 * r)
    im_resized = cv2.resize(img, (nw, nh))
    canvas = (np.ones((H, W, 3), dtype=np.uint8) * 114)
    top = (H - nh) // 2
    left = (W - nw) // 2
    canvas[top:top+nh, left:left+nw] = im_resized
    inp = canvas.astype(np.float32) / 255.0
    inp = np.transpose(inp, (2,0,1))[None]  # NCHW
    safe_print(f"Running onnxruntime inference with input shape {inp.shape}")
    outs = sess.run(None, {sess.get_inputs()[0].name: inp})
    safe_print(f"Got {len(outs)} output tensors.")
    for i, o in enumerate(outs):
        a = np.array(o)
        safe_print(f" - out[{i}] shape={a.shape} dtype={a.dtype} min={a.min()} max={a.max()}")
    # quick heuristic: detect if output values look normalized (<=1) or absolute coords
    vals = np.concatenate([np.ravel(np.array(o, dtype=np.float32)) for o in outs])
    safe_print(f"Output stats: min={float(vals.min()):.6f}, max={float(vals.max()):.6f}, mean={float(vals.mean()):.6f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="path to .pt weights")
    parser.add_argument("--out", default=None, help="output onnx path (optional)")
    parser.add_argument("--imgsz", nargs=2, type=int, default=[800,480], help="model input H W (e.g. 800 480)")
    parser.add_argument("--opset", type=int, default=13)
    parser.add_argument("--dynamic", type=lambda x: x.lower() in ('1','true','yes'), default=False)
    parser.add_argument("--simplify", type=lambda x: x.lower() in ('1','true','yes'), default=False)
    parser.add_argument("--nms", type=lambda x: x.lower() in ('1','true','yes'), default=False)
    parser.add_argument("--test_image", default=None, help="optional test image for onnxruntime quick check")
    args = parser.parse_args()

    safe_print(f"Loading model {args.weights}")
    from ultralytics import YOLO
    model = YOLO(args.weights)

    export_kwargs = {
        "format": "onnx",
        "opset": args.opset,
        "dynamic": args.dynamic,
        "simplify": False,   # we will handle simplify explicitly after check
        "imgsz": (args.imgsz[0], args.imgsz[1])
    }
    # try to pass nms if user requested; ultralytics may accept 'nms' or not depending on version
    if args.nms:
        export_kwargs["nms"] = True
    # attempt to export (robust to ultralytics variations)
    try:
        out_path = try_export(model, export_kwargs)
    except Exception as e:
        safe_print("Export failed with exception:")
        traceback.print_exc()
        sys.exit(1)

    # out_path may be a Path or string; unify
    out_path = str(out_path) if out_path is not None else args.out
    if args.out:
        # move/rename exported file if user asked
        try:
            os.replace(out_path, args.out)
            out_path = args.out
        except Exception:
            safe_print("Could not rename exported file; using original path: " + out_path)

    safe_print("Exported ONNX: " + out_path)

    # 1) run onnx checker + inspect
    try:
        inspect_onnx(out_path)
    except Exception as e:
        safe_print("ONNX check failed:")
        traceback.print_exc()
        # still continue to optional runtime test

    # 2) optional simplify
    if args.simplify:
        try:
            safe_print("Attempting to simplify ONNX with onnx-simplifier...")
            from onnxsim import simplify
            import onnx
            m = onnx.load(out_path)
            m_simp, check = simplify(m)
            if check:
                simp_path = out_path.replace(".onnx","_simp.onnx")
                onnx.save(m_simp, simp_path)
                safe_print("Saved simplified ONNX to "+simp_path)
                out_path = simp_path
            else:
                safe_print("Simplifier check failed, keeping original.")
        except Exception:
            safe_print("onnx simplifier failed (maybe not installed). Skipping simplification.")
            traceback.print_exc()

    # 3) optional runtime quick check
    if args.test_image:
        try:
            runtime_infer_check(out_path, args.test_image, tuple(args.imgsz))
        except Exception:
            safe_print("Runtime quick check failed:")
            traceback.print_exc()

    safe_print("DONE")

if __name__ == "__main__":
    main()
