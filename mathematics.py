import ast
import operator
import os
import re
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# 1. Load the pre-trained CNN model (supports Colab /content path or current folder)
MODEL_PATH = "/content/math_solver_model.h5" if os.path.exists("/content/math_solver_model.h5") else "math_solver_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# 2. Exact class mapping (do not change the order)
class_names = ['%', '*', '+', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '[', ']']

# Safe operators for AST math evaluation
SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
}
SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_ast_node(node):
    """Recursively evaluates a restricted math AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in SAFE_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        return SAFE_BIN_OPS[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_UNARY_OPS:
        operand = _eval_ast_node(node.operand)
        return SAFE_UNARY_OPS[type(node.op)](operand)
    else:
        raise ValueError("Unsupported operation in expression")


def calculate_expression(tokens, percent_as_division=False):
    """
    Takes a list of recognized character tokens (e.g. ['5', '*', '3']),
    cleans and evaluates the math expression, and returns:
        (display_expression, formatted_result, error_message)
    """
    if not tokens:
        return "", None, "No characters to calculate."

    raw_expr = "".join(tokens)
    display_expr = raw_expr.replace("%", "/") if percent_as_division else raw_expr

    eval_expr = raw_expr.replace("[", "(").replace("]", ")")
    if percent_as_division:
        eval_expr = eval_expr.replace("%", "/")

    # Strip leading zeros from multi-digit integers (e.g., "05+3" -> "5+3")
    eval_expr = re.sub(r"\b0+(\d+)", r"\1", eval_expr)

    # Support implicit multiplication: 2(3+4) -> 2*(3+4), (2+3)(4+5) -> (2+3)*(4+5), (2+3)4 -> (2+3)*4
    eval_expr = re.sub(r"(\d|\))\(", r"\1*(", eval_expr)
    eval_expr = re.sub(r"\)(\d)", r")*\1", eval_expr)

    try:
        tree = ast.parse(eval_expr, mode="eval")
        value = _eval_ast_node(tree)

        if isinstance(value, float) and value.is_integer():
            formatted = str(int(value))
        elif isinstance(value, float):
            formatted = f"{value:.4f}".rstrip("0").rstrip(".")
        else:
            formatted = str(value)

        return display_expr, formatted, None

    except ZeroDivisionError:
        return display_expr, None, "Math Error: Division by zero"
    except (SyntaxError, ValueError, TypeError):
        return display_expr, None, f"Invalid mathematical expression: '{display_expr}'"


def rotate_image(img, angle=0):
    """Rotates an image counter-clockwise by 0, 90, 180, or 270 degrees."""
    if angle == 0:
        return img
    elif angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    else:
        raise ValueError("angle must be one of 0, 90, 180, or 270")


def extract_clean_ink_mask(gray_img, remove_ruled_lines=True):
    """
    Produces a sharp, connected binary ink mask (255 = ink, 0 = background)
    using morphological background illumination normalization.
    """
    h, w = gray_img.shape

    scale = 0.25 if max(h, w) > 400 else 1.0
    small_w = max(16, int(round(w * scale)))
    small_h = max(16, int(round(h * scale)))
    small = cv2.resize(gray_img, (small_w, small_h), interpolation=cv2.INTER_AREA)

    k_bg = max(15, (min(small_h, small_w) // 4) | 1)
    bg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, bg_kernel)
    bg_small = cv2.GaussianBlur(bg_small, (15, 15), 0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    norm = np.clip((gray_img.astype("float32") / np.maximum(bg.astype("float32"), 1.0)) * 255.0, 0, 255).astype("uint8")
    inv = 255 - norm

    if int(np.max(inv)) <= 20:
        return np.zeros_like(gray_img, dtype=np.uint8)

    _, mask = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Remove only long page-wide horizontal ruled lines
    if remove_ruled_lines:
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 3), 1))
        horiz_lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, horiz_kernel)
        mask = cv2.subtract(mask, horiz_lines)

    # Remove tiny paper speckles while preserving crisp stroke edges
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return mask


def merge_overlapping_boxes(boxes):
    """
    Merges bounding boxes that overlap or belong to disconnected strokes of the
    same character (e.g., arms of '*' or detached top bar of '5').
    """
    if len(boxes) <= 1:
        return boxes

    merged = [list(b) for b in boxes]
    changed = True

    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            for j in range(i + 1, n):
                x1, y1, w1, h1 = merged[i]
                x2, y2, w2, h2 = merged[j]

                ax2, ay2 = x1 + w1, y1 + h1
                bx2, by2 = x2 + w2, y2 + h2

                inter_w = max(0, min(ax2, bx2) - max(x1, x2))
                inter_h = max(0, min(ay2, by2) - max(y1, y2))
                inter_area = inter_w * inter_h
                min_area = max(1, min(w1 * h1, w2 * h2))

                overlap_ratio = inter_area / float(min_area)
                x_overlap_ratio = inter_w / float(max(1, min(w1, w2)))
                y_gap = max(0, max(y1, y2) - min(ay2, by2))
                vertically_associated = (x_overlap_ratio > 0.55) and (y_gap < max(h1, h2) * 0.30)

                if overlap_ratio > 0.12 or vertically_associated:
                    nx1 = min(x1, x2)
                    ny1 = min(y1, y2)
                    nx2 = max(ax2, bx2)
                    ny2 = max(ay2, by2)
                    merged[i] = [nx1, ny1, nx2 - nx1, ny2 - ny1]
                    merged.pop(j)
                    changed = True
                    break
            if changed:
                break

    return [tuple(b) for b in merged]


def segment_characters(gray_img, min_area=None):
    """
    Finds individual handwritten characters on a page and returns:
        (ordered_boxes, full_mask)
    sorted in reading order (top-to-bottom rows, left-to-right within each row).
    """
    full_mask = extract_clean_ink_mask(gray_img, remove_ruled_lines=True)

    img_h, img_w = gray_img.shape
    if min_area is None:
        min_area = max(80, int(img_h * img_w * 0.00015))

    # Bridge slight pen gaps ONLY on the temporary contour mask
    k_bridge = max(3, int(round(min(img_h, img_w) * 0.015)) | 1)
    bridged = cv2.morphologyEx(
        full_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bridge, k_bridge))
    )
    contours, _ = cv2.findContours(bridged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    raw_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h

        if area < min_area:
            continue
        if w > 0.85 * img_w and h > 0.85 * img_h:
            continue
        if w < 6 or (h < 10 and w < 18):
            continue

        raw_boxes.append((x, y, w, h))

    merged_boxes = merge_overlapping_boxes(raw_boxes)

    boxes = []
    for (x, y, w, h) in merged_boxes:
        pad_x = max(4, int(w * 0.08))
        pad_y = max(4, int(h * 0.08))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)
        boxes.append((x1, y1, x2 - x1, y2 - y1))

    if not boxes:
        return [], full_mask

    boxes.sort(key=lambda b: b[1])
    rows = []
    for box in boxes:
        x, y, w, h = box
        center_y = y + h / 2.0
        placed = False
        for row in rows:
            row_center_y = np.mean([r[1] + r[3] / 2.0 for r in row])
            row_h = np.mean([r[3] for r in row])
            if abs(center_y - row_center_y) < max(row_h, h) * 0.7:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    ordered_boxes = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        ordered_boxes.extend(row)

    return ordered_boxes, full_mask


def prepare_28x28_input(mask_crop, target_size=24, target_stroke_px=2.0):
    """
    Converts a single binary ink crop (255 = ink, 0 = background) into the exact
    format expected by the model:
    - 28x28 grayscale (1 channel)
    - Normalized stroke thickness, solid BLACK character on pure WHITE background
    - Normalized to [0.0, 1.0], shape (28, 28, 1)
    """
    ys, xs = np.where(mask_crop > 0)
    if len(xs) == 0 or len(ys) == 0:
        blank = np.full((28, 28), 255, dtype=np.uint8)
        return (blank.astype("float32") / 255.0).reshape(28, 28, 1), blank

    tight_ink = mask_crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = tight_ink.shape
    max_dim = max(h, w)
    scale = float(target_size) / max_dim

    # Estimate current stroke radius via distance transform
    dist = cv2.distanceTransform((tight_ink > 0).astype(np.uint8), cv2.DIST_L2, 5)
    nz = dist[dist > 0]
    current_radius = float(np.percentile(nz, 85)) if len(nz) > 0 else 1.0

    # Thicken ONLY if strokes are thinner than target_stroke_px after downscaling
    desired_orig_radius = (target_stroke_px / 2.0) / scale
    extra_radius = int(round(desired_orig_radius - current_radius))
    max_safe_extra = max(1, int(round(max_dim * 0.055)))
    extra_radius = max(0, min(extra_radius, max_safe_extra))

    if extra_radius > 0:
        pad = extra_radius + 2
        padded = cv2.copyMakeBorder(tight_ink, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        k = 2 * extra_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        thick_ink = cv2.dilate(padded, kernel, iterations=1)
    else:
        thick_ink = tight_ink

    ys, xs = np.where(thick_ink > 0)
    if len(xs) > 0 and len(ys) > 0:
        thick_ink = thick_ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Aspect-ratio preserving resize into target_size x target_size
    h, w = thick_ink.shape
    scale = float(target_size) / max(h, w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized_ink = cv2.resize(thick_ink, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Keep strokes deep black without over-bloating anti-aliased edges
    resized_ink = np.clip(resized_ink.astype("float32") * 1.35, 0, 255).astype("uint8")

    # Center on 28x28 canvas and invert (black text = 0, white bg = 255)
    canvas_ink = np.zeros((28, 28), dtype=np.uint8)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas_ink[top:top + new_h, left:left + new_w] = resized_ink

    final_28x28 = 255 - canvas_ink
    model_input = (final_28x28.astype("float32") / 255.0).reshape(28, 28, 1)
    return model_input, final_28x28


def disambiguate_3_vs_5(mask_crop, probs):
    """
    Uses upper-middle stroke geometry to resolve uncertain '3' vs '5' predictions
    (especially flat-top handwritten '3's).
    - In '5', the upper stem drops on the LEFT half (center_x < 0.44).
    - In '3', the upper stroke drops on the RIGHT half (center_x > 0.52).
    """
    idx_3 = class_names.index('3')
    idx_5 = class_names.index('5')
    best_idx = int(np.argmax(probs))
    best_conf = float(probs[best_idx])

    # Only intervene when the CNN is uncertain (< 85%) and both '3' and '5' are contenders
    if best_idx not in (idx_3, idx_5) or best_conf >= 0.85:
        return best_idx, best_conf * 100.0, False
    if probs[idx_3] < 0.08 or probs[idx_5] < 0.08:
        return best_idx, best_conf * 100.0, False

    ys, xs = np.where(mask_crop > 0)
    if len(xs) == 0 or len(ys) == 0:
        return best_idx, best_conf * 100.0, False

    tight = mask_crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = tight.shape
    if h < 12 or w < 8:
        return best_idx, best_conf * 100.0, False

    # Inspect upper-middle band below the top bar and above the middle waist
    band = tight[int(h * 0.18):int(h * 0.38), :]
    _, bx = np.where(band > 0)
    if len(bx) == 0:
        return best_idx, best_conf * 100.0, False

    upper_center_x = float(np.mean(bx)) / float(w)
    combined_conf = float(probs[idx_3] + probs[idx_5]) * 100.0

    if upper_center_x > 0.52:
        return idx_3, max(float(probs[idx_3]) * 100.0, combined_conf * 0.90), (best_idx != idx_3)
    elif upper_center_x < 0.44:
        return idx_5, max(float(probs[idx_5]) * 100.0, combined_conf * 0.90), (best_idx != idx_5)

    return best_idx, best_conf * 100.0, False


def predict_character_ensemble(mask_crop):
    """
    Runs inference across 4 fill sizes & stroke weights, averages probabilities,
    and applies geometric disambiguation when the CNN is uncertain between '3' and '5'.
    """
    variants = [
        (22, 1.8),
        (24, 2.0),
        (24, 2.4),
        (26, 2.2),
    ]
    batch = []
    previews = []

    for t_size, t_stroke in variants:
        inp, prev = prepare_28x28_input(mask_crop, target_size=t_size, target_stroke_px=t_stroke)
        batch.append(inp)
        previews.append(prev)

    batch_arr = np.stack(batch, axis=0)  # shape: (4, 28, 28, 1)
    probs = np.mean(model.predict(batch_arr, verbose=0), axis=0)

    top3_idx = np.argsort(probs)[::-1][:3]
    top3 = [(class_names[i], float(probs[i]) * 100.0) for i in top3_idx]

    best_idx, conf, refined = disambiguate_3_vs_5(mask_crop, probs)
    label = class_names[best_idx]

    return label, conf, top3, previews[1], refined


def read_and_calculate(
    image_path,
    rotate_deg=0,
    percent_as_division=False,
    show_output=True,
    auto_download=True,
):
    """
    Detects every handwritten digit/operator in the image, predicts each one,
    calculates the mathematical result, saves the annotated output image,
    and displays visual confirmation.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")

    upright = rotate_image(img, angle=rotate_deg)
    boxes, full_mask = segment_characters(upright)

    if not boxes:
        print("No characters detected. Try adjusting rotate_deg or lighting.")
        return "", None

    results = []
    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        mask_crop = full_mask[y:y + h, x:x + w]
        label, conf, top3, preview_28, refined = predict_character_ensemble(mask_crop)

        results.append({
            "index": idx,
            "box": (x, y, w, h),
            "label": label,
            "confidence": conf,
            "preview_28": preview_28,
        })

        top3_str = ", ".join([f"'{c}': {p:.1f}%" for c, p in top3])
        note = " [3/5 shape-verified]" if refined else ""
        print(f"Char {idx}: '{label}' ({conf:.2f}%){note}  | CNN Top-3: [{top3_str}]")

    tokens = [r["label"] for r in results]
    display_expr, calc_result, error_msg = calculate_expression(
        tokens, percent_as_division=percent_as_division
    )

    print(f"\nRecognized Expression : {display_expr}")
    if error_msg is None:
        final_banner = f"{display_expr} = {calc_result}"
        print(f"Calculated Result     : {calc_result}")
    else:
        final_banner = f"{display_expr}  ({error_msg})"
        print(f"Calculation Status    : {error_msg}")

    vis = cv2.cvtColor(upright, cv2.COLOR_GRAY2BGR)
    for r in results:
        x, y, w, h = r["box"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 180, 0), 3)
        cv2.putText(
            vis,
            f"{r['label']} ({r['confidence']:.0f}%)",
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 140, 0),
            2,
        )

    output_filename = "/content/project_output.png" if os.path.exists("/content") else "project_output.png"

    plt.figure(figsize=(9, 4.5))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(f"Result: {final_banner}", fontsize=13, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(output_filename, dpi=300, bbox_inches="tight")
    print(f"Saved output image to : {output_filename}")

    if show_output:
        plt.show()
    else:
        plt.close()

    if auto_download and os.path.exists("/content"):
        try:
            from google.colab import files
            files.download(output_filename)
        except Exception as e:
            print(f"Could not trigger automatic download ({e}). Download '{output_filename}' from the Files sidebar.")

    if show_output:
        n = len(results)
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.0))
        if n == 1:
            axes = [axes]

        for ax, r in zip(axes, results):
            ax.imshow(r["preview_28"], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"Pred: {r['label']} ({r['confidence']:.1f}%)")
            ax.axis("off")

        plt.tight_layout()
        plt.show()

    return display_expr, calc_result


print("Model loaded and ready!")

if __name__ == "__main__":
    # Set percent_as_division=True if your model maps division to '%'
    read_and_calculate(
        "/content/image pic2.png",
        rotate_deg=0,
        percent_as_division=False,
        show_output=True,
        auto_download=True,
    )
