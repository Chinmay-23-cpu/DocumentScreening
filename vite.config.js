import { defineConfig } from "vite";
export default defineConfig({
  server: {
    host:"127.0.0.1",
    fs:{deny:[".env",".env.*","*.{crt,pem,key,password,sqlite,sqlite-*}","**/.git/**","**/.local/**",
        "**/ssim_dataset/**","**/output/**","**/private/**","**/debug_out/**","**/.venv*/**"]},
    proxy: { "/api": "http://127.0.0.1:8000" } },
  build: { outDir: "dist" }
});
