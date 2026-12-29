# Glass Samples

**Goal.** Final renders reach the glass quality of many samples without paying for them over the whole picture.
Measured on a 4K still (Pod B-24, RTX 4090, test script): 160 samples everywhere and 1,024 on glass took 274 s,
against 1,340 s for 1,024 everywhere, with glass as clean and the rest at 160 quality.

**Scope.** A render option `glass_samples` (Sampling, off by default, final renders only), set in Render Settings or
by script. The film marks the pixels in which a camera sample sees glass (Principled transmission or see-through
surfaces at the first hit). After the frame's samples those pixels, widened by 2, go on. Stop and resume, tiles, time
limit and adaptive sampling keep working.

**Out of scope.** The viewport; glass seen in mirrors or only behind other glass; scenes with a shadow catcher;
picking the count automatically; widening the mask across the tile borders of very large (tiled) pictures.

**Acceptance.**
- Off: every picture has the same bits as before.
- On: pixels away from glass have the same bits as with it off; glass pixels hold `glass_samples` samples.
- A render stopped in the glass and started again gives the same bits as one in a single go.
- On the Pod B-24 shot the built setting matches the test script's time and picture within noise.
