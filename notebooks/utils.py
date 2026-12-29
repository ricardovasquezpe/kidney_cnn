import hashlib
from PIL import Image
import numpy as np
import cv2

def count_images(folders):
    results = []

    for folder in folders:
        total = sum(1 for file in folder.iterdir() if file.is_file())

        results.append({
            "Folder": folder.name,
            "Total": total
        })

    return results

def list_duplicates(folders):
    duplicates = []

    for folder in folders:
        hashes = {}

        for image in sorted(folder.iterdir()):
            if not image.is_file():
                continue

            try:
                with Image.open(image) as img:
                    img.load()
            except OSError:
                continue

            image_hash = hashlib.sha256(image.read_bytes()).hexdigest()

            if image_hash in hashes:
                duplicates.append({
                    "Folder": folder.name,
                    "Original": hashes[image_hash].name,
                    "Duplicate": image.name
                })
            else:
                hashes[image_hash] = image

    return duplicates

def list_visual_duplicates(folders, threshold=0.99):
    results = []

    for folder in folders:
        images = []
        thumbnails = []

        # Step 1: Generate normalized thumbnails
        for image in sorted(folder.iterdir()):
            if not image.is_file():
                continue

            try:
                with Image.open(image) as img:
                    thumbnail = img.convert("L").resize((32, 32))
                    pixels = np.array(thumbnail, dtype=np.float32).flatten()

                pixels = pixels - pixels.mean()
                pixels = pixels / (np.linalg.norm(pixels) + 1e-8)

                thumbnails.append(pixels)
                images.append(image)

            except OSError:
                continue

        if len(images) < 2:
            continue

        thumbnails = np.array(thumbnails)

        # Step 2: Calculate thumbnail correlations
        correlations = thumbnails @ thumbnails.T

        candidates = np.argwhere(
            np.triu(correlations, k=1) >= 0.95
        )

        # Step 3: Compare original images
        for i, j in candidates:
            with Image.open(images[i]) as img:
                pixels_a = np.array(img.convert("L"))

            with Image.open(images[j]) as img:
                pixels_b = np.array(img.convert("L"))

            if pixels_a.shape != pixels_b.shape:
                continue

            correlation = np.corrcoef(
                pixels_a.flatten(),
                pixels_b.flatten()
            )[0, 1]

            if not np.isfinite(correlation) or correlation < threshold:
                continue

            # Step 4: Exclude shared black background
            mask = (pixels_a > 10) | (pixels_b > 10)

            if not mask.any():
                continue

            region_a = pixels_a[mask]
            region_b = pixels_b[mask]

            # Step 5: Calculate pixel clipping
            clipping_a = np.mean(
                (region_a == 0) | (region_a == 255)
            ) * 100

            clipping_b = np.mean(
                (region_b == 0) | (region_b == 255)
            ) * 100

            # Step 6: Identify original and duplicate
            if clipping_a <= clipping_b:
                original = images[i].name
                duplicate = images[j].name
                original_clipping = clipping_a
                duplicate_clipping = clipping_b
            else:
                original = images[j].name
                duplicate = images[i].name
                original_clipping = clipping_b
                duplicate_clipping = clipping_a

            results.append({
                "Folder": folder.name,
                "Original": original,
                "Duplicate": duplicate,
                "Pearson": round(correlation, 5),
                "Original Clipping (%)": round(original_clipping, 4),
                "Duplicate Clipping (%)": round(duplicate_clipping, 4)
            })

    return results

def validate_images(folders):
    results = []

    for folder in folders:
        for file in folder.iterdir():
            if not file.is_file():
                continue

            is_valid = False
            reason = None

            try:
                if file.stat().st_size == 0:
                    reason = "Empty file"
                else:
                    with Image.open(file) as img:
                        img.load()
                        is_valid = True

            except Image.UnidentifiedImageError:
                reason = "Unrecognized format"

            except OSError:
                reason = "Corrupted file"

            results.append({
                "folder": folder.name,
                "image": file.name,
                "isValid": is_valid,
                "reason": reason
            })

    return results

def list_paired_annotated_images(folders, threshold=95, distance=4):
    results = []

    for folder in folders:
        thumbnails = []
        paths = []
        hashes = set()

        # Step 1: Exclude exact duplicates
        for image in sorted(folder.iterdir()):
            if not image.is_file():
                continue

            image_hash = hashlib.sha256(image.read_bytes()).hexdigest()

            if image_hash in hashes:
                continue

            hashes.add(image_hash)

            # Step 2: Generate thumbnails
            try:
                with Image.open(image) as img:
                    thumbnail = img.convert("L").resize((16, 16))
                    thumbnails.append(np.array(thumbnail, dtype=np.float32))
                    paths.append(image)

            except OSError:
                continue

        thumbnails = np.array(thumbnails)

        # Step 3: Compare thumbnails
        for i in range(len(paths)):
            differences = np.abs(thumbnails[i + 1:] - thumbnails[i])
            distances = differences.mean(axis=(1, 2))

            candidates = np.where(distances <= distance)[0]

            # Step 4: Compare original images
            for candidate in candidates:
                j = i + 1 + candidate

                with Image.open(paths[i]) as img:
                    pixels_a = np.array(img.convert("RGB"))

                with Image.open(paths[j]) as img:
                    pixels_b = np.array(img.convert("RGB"))

                if pixels_a.shape != pixels_b.shape:
                    continue

                similarity = np.mean(
                    np.all(pixels_a == pixels_b, axis=2)
                ) * 100

                # Step 5: Identify pairs
                if threshold <= similarity < 100:

                    diff = pixels_a.astype(np.int16) - pixels_b.astype(np.int16)

                    # Step 6: Identify possible annotations
                    brighter_a = np.sum(np.max(diff, axis=2) > 30)
                    brighter_b = np.sum(np.max(-diff, axis=2) > 30)

                    if brighter_a >= brighter_b:
                        annotated = paths[i].name
                        unannotated = paths[j].name
                    else:
                        annotated = paths[j].name
                        unannotated = paths[i].name

                    results.append({
                        "Folder": folder.name,
                        "Annotated Image": annotated,
                        "Unannotated Image": unannotated,
                        "Similarity (%)": round(similarity, 2)
                    })

    return results

def apply_ultrasound_mask(pixels):
    # Step 1: Reduce noise
    blurred = cv2.GaussianBlur(pixels, (7, 7), 0)

    # Step 2: Separate content from black background
    _, binary = cv2.threshold(
        blurred, 10, 255, cv2.THRESH_BINARY
    )

    # Step 3: Remove small external elements
    kernel = np.ones((7, 7), np.uint8)
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )

    # Step 4: Detect contours
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError("No ultrasound region detected")

    # Step 5: Combine large regions
    large_contours = [
        contour for contour in contours
        if cv2.contourArea(contour) >= 0.02 * pixels.size
    ]

    contour = cv2.convexHull(
        np.vstack(large_contours)
        if large_contours
        else max(contours, key=cv2.contourArea)
    )

    # Step 6: Create mask
    mask = np.zeros_like(pixels)
    cv2.drawContours(mask, [contour], -1, 255, -1)

    # Step 7: Apply mask
    processed = cv2.bitwise_and(
        pixels, pixels, mask=mask
    )

    return processed, mask