# Qwen3-VL picture-to-outfit: pass mark (written 2026-12-25, before any run)

Models: Qwen/Qwen3-VL-2B-Instruct and Qwen/Qwen3-VL-4B-Instruct, ready-made, no training. Either passing counts; the smaller
passing one is preferred. Same prompt for both, written before the first run and not tuned to the results. Greedy decoding, one try.

Pictures: at least 10 real pictures that are free to use (public domain, CC0 or CC BY / BY-SA), some fantasy outfits. The expected
answer for each is written down from looking at the picture before the model runs. Main figure only.

A picture **passes** when:
1. every main garment our settings can name (top, skirt or trousers, cape or cloak, belt) is there, and no main garment is invented;
2. top and skirt lengths are within one step (waist, hip, thigh, knee, calf, ankle), and sleeves within one step (none, short,
   elbow, long);
3. a gown may be answered as a long top or as top plus skirt.

**Pass: at least 8 of 10 pictures (80 %).** Colour, fabric, neckline and fit are reported but do not decide.

Counted separately, never against the model: things our settings cannot describe yet (armor, chainmail, open coats, layered tops,
hats, boots, gloves). If most failures would come from those, say so and repeat the test once those pieces exist.
