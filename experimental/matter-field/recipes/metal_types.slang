struct Finish { float4 lo, hi, bare, a, b, c, d; float4 l1[3], l2[3]; };   // a: metal matte shiny coat; b: coat's roughness, share, sharp, scratch; c: scale fray grain edge; d: edge radius, chip, relief, glass
StructuredBuffer<Finish> looks;
