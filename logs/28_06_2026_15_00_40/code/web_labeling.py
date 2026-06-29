import os
import json
from http.server import HTTPServer, SimpleHTTPRequestHandler
import urllib.parse

def main():
    rgb_dir = "/mnt/RobustIntentionData230511/28_11_2025_14_44_57-20251130T090255Z-1-001/28_11_2025_14_44_57/t_cam2_rgb"
    out_txt = "/mnt/RobustIntentionData230511/28_11_2025_14_44_57-20251130T090255Z-1-001/label.txt"
    
    files = sorted([f for f in os.listdir(rgb_dir) if f.endswith('.png')], key=lambda x: int(os.path.splitext(x)[0]))
    labels = {}
    
    if os.path.exists(out_txt):
        with open(out_txt, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    labels[parts[0]] = parts[1]

    class LabelingHandler(SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/':
                self.send_response(200)
                self.send_header('Content-type', 'text/html')
                self.end_headers()
                
                # Find first unlabeled index
                start_idx = 0
                for i, fname in enumerate(files):
                    if os.path.splitext(fname)[0] not in labels:
                        start_idx = i
                        break
                        
                html = f"""
                <html>
                <head>
                    <title>Manual Labeling</title>
                    <style>
                        body {{ font-family: Arial, sans-serif; text-align: center; background: #1e1e1e; color: #ffffff; margin: 0; padding: 20px; }}
                        img {{ max-width: 100%; height: auto; border: 4px solid #444; border-radius: 8px; margin-top: 20px; max-height: 70vh; }}
                        .info {{ margin: 10px; font-size: 24px; }}
                        .help {{ color: #aaaaaa; margin-top: 20px; font-size: 18px; }}
                        .highlight {{ color: #00ff00; font-weight: bold; font-size: 28px; }}
                        .container {{ max-width: 1000px; margin: auto; }}
                    </style>
                </head>
                <body>
                    <div class="container">
                        <div class="info">
                            Frame <b><span id="frame_num"></span></b> 
                            <span style="color:#888;">(<span id="idx"></span> / {len(files)})</span><br>
                            Current Label: <span id="lbl" class="highlight"></span>
                        </div>
                        <div>
                            <img id="image" src="">
                        </div>
                        <div class="help">
                            ⌨️ Press <b>0</b>, <b>1</b>, or <b>2</b> to label and go next.<br>
                            ⏪ Press <b>b</b> to go back to the previous frame.
                        </div>
                    </div>
                    <script>
                        const files = {json.dumps(files)};
                        const labels = {json.dumps(labels)};
                        let idx = {start_idx};
                        
                        function update() {{
                            if (idx < 0) idx = 0;
                            if (idx >= files.length) {{
                                document.getElementById('image').style.display = 'none';
                                document.getElementById('frame_num').innerText = "FINISHED!";
                                document.getElementById('lbl').innerText = "All Done!";
                                return;
                            }}
                            const fname = files[idx];
                            const fnum = fname.split('.')[0];
                            document.getElementById('frame_num').innerText = fnum;
                            document.getElementById('idx').innerText = idx + 1;
                            document.getElementById('image').src = '/image/' + fname;
                            document.getElementById('lbl').innerText = labels[fnum] !== undefined ? labels[fnum] : "Unlabeled";
                        }}
                        
                        window.addEventListener('keydown', function(e) {{
                            const key = e.key;
                            if (['0', '1', '2'].includes(key)) {{
                                const fname = files[idx];
                                const fnum = fname.split('.')[0];
                                labels[fnum] = key;
                                
                                fetch('/label?fnum=' + fnum + '&val=' + key).then(() => {{
                                    idx++;
                                    update();
                                }});
                            }} else if (key === 'b') {{
                                idx--;
                                update();
                            }}
                        }});
                        
                        update();
                    </script>
                </body>
                </html>
                """
                self.wfile.write(html.encode('utf-8'))
                
            elif self.path.startswith('/image/'):
                fname = urllib.parse.unquote(self.path.split('/')[-1])
                img_path = os.path.join(rgb_dir, fname)
                if os.path.exists(img_path):
                    self.send_response(200)
                    self.send_header('Content-type', 'image/png')
                    self.end_headers()
                    with open(img_path, 'rb') as f:
                        self.wfile.write(f.read())
                else:
                    self.send_response(404)
                    self.end_headers()
                    
            elif self.path.startswith('/label'):
                query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                if 'fnum' in query and 'val' in query:
                    fnum = query['fnum'][0]
                    val = query['val'][0]
                    labels[fnum] = val
                    
                    # Save automatically
                    with open(out_txt, 'w') as f:
                        for fn in sorted(labels.keys(), key=lambda x: int(x)):
                            f.write(f"{fn} {labels[fn]}\n")
                            
                    self.send_response(200)
                    self.end_headers()

    server = HTTPServer(('0.0.0.0', 8080), LabelingHandler)
    print("="*60)
    print("🚀 Web Labeling Server Started!")
    print("Click this link in VS Code or open in your browser:")
    print("👉 http://localhost:8080")
    print("="*60)
    print("Press Ctrl+C to stop the server.")
    server.serve_forever()

if __name__ == '__main__':
    main()
