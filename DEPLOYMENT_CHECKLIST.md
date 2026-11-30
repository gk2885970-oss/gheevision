# Deployment checklist

- [ ] Collect and verify independent original photos for all four labels.
- [ ] Freeze written label definitions and capture protocol.
- [ ] Train classifier and inspect confusion matrix, per-class precision/recall/F1.
- [ ] Test on genuinely unseen images from different capture sessions/devices.
- [ ] Confirm `backend/models/ghee_resnet18.pth` loads locally.
- [ ] Run API tests and verify 503 before model installation / 200 after.
- [ ] Deploy FastAPI backend to Render; set `CORS_ORIGINS`.
- [ ] Deploy React frontend to Vercel; set `VITE_API_URL`.
- [ ] Test image upload from mobile and desktop.
- [ ] Add chapati detector before claiming mixed-thali automatic detection.
- [ ] Publish model limitations and dataset provenance.
