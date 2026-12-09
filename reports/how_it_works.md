1. The user selects a leaf photo in the browser or in the local Training import screen.
2. The app checks the selected file type and reports bad files without replacing any existing photo.
3. Bulk-imported photos are saved only on this computer in `data/real/`.
4. The filename provides the plant, visual label, lighting, and shot metadata.
5. Optional metadata files add camera, location group, annotator, and public dataset license details.
6. The Python pipeline reads image bytes but never edits the original photo.
7. It records SHA-256, perceptual similarity, sharpness, brightness, and label-uncertainty warnings.
8. Photos of the same plant are assigned together so that plant cannot appear in both train and test.
9. The baseline and MobileNetV2 produce class confidence; poor-quality or unsupported photos are abstained.
10. The app calls the result an educational visual screening, not an agricultural diagnosis.
