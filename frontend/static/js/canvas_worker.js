self.onmessage = (event) => {
  const { width, height, layerName, evidences } = event.data;
  const offW = Math.min(width || 800, 600);
  const scale = offW / (width || 800);
  const offH = Math.max(1, Math.round((height || 600) * scale));
  const pixels = new Uint8ClampedArray(offW * offH * 4);
  const palette = {
    noise_residual: [56, 189, 248],
    noise_variance: [34, 197, 94],
    ela: [249, 115, 22],
    jpeg_grid: [168, 85, 247],
    copy_move: [59, 130, 246],
    edge_sharpness: [236, 72, 153],
    combined: [239, 68, 68],
  };
  const c = palette[layerName] || [239, 68, 68];

  if (layerName === "jpeg_grid") {
    for (let y = 0; y < offH; y += 16) {
      for (let x = 0; x < offW; x++) {
        const idx = (y * offW + x) * 4;
        pixels[idx] = c[0]; pixels[idx + 1] = c[1]; pixels[idx + 2] = c[2]; pixels[idx + 3] = 75;
      }
    }
  }

  (evidences || []).forEach((ev) => {
    if (!ev.bbox || ev.bbox.length !== 4) return;
    const [x1, y1, x2, y2] = ev.bbox.map((v) => Math.round(v * scale));
    const pad = 16;
    const minX = Math.max(0, x1 - pad), minY = Math.max(0, y1 - pad);
    const maxX = Math.min(offW - 1, x2 + pad), maxY = Math.min(offH - 1, y2 + pad);
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    const rx = Math.max(12, (x2 - x1) / 2 + pad), ry = Math.max(12, (y2 - y1) / 2 + pad);
    const isSrc = ev.role_in_graph === "source_bg" || ev.role_in_graph === "source_digit";
    const rgb = isSrc ? [59, 130, 246] : c;
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const d2 = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
        if (d2 > 1) continue;
        const idx = (y * offW + x) * 4;
        pixels[idx] = rgb[0]; pixels[idx + 1] = rgb[1]; pixels[idx + 2] = rgb[2];
        pixels[idx + 3] = Math.max(pixels[idx + 3], Math.round((1 - d2) * 160));
      }
    }
  });

  self.postMessage({ width: offW, height: offH, pixels }, [pixels.buffer]);
};
