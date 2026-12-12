export default { content: ["./index.html","./src/**/*.{ts,tsx}"], theme: { extend: {
  colors: { sun:"#FF4D00", ink:"#0A0A0A", paper:"#F4F1EA", mint:"#C8F54A", coral:"#FFC9B3", sky:"#E4DFD3" },
  fontFamily: { display:["Archivo","Impact","sans-serif"], sans:["Inter","system-ui","sans-serif"], mono:["JetBrains Mono","ui-monospace","monospace"] },
  boxShadow: { hard:"6px 6px 0 #0A0A0A", hardlg:"12px 12px 0 #0A0A0A" },
  keyframes: { marquee:{ to:{ transform:"translateX(-50%)" } }, spin:{ to:{ transform:"rotate(360deg)" } } },
  animation: { marquee:"marquee 22s linear infinite", "spin-slow":"spin 8s linear infinite" } } }, plugins: [] };
