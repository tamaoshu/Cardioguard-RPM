# Версії стеку (Session 6 / Етап 8)

Дати й статус підтримки — **лише** з офіційних сторінок (URL у таблиці).
Pinned = те, що реально в репо / ENV на 2026-12-12.

| Компонент | Pinned у проєкті | Реліз / generation | Підтримка (офіційно) | Джерело |
|-----------|------------------|--------------------|----------------------|---------|
| Spring Boot | **4.1.3** на `chore/spring-boot-4.1`; **3.3.5** на `fix/review-2026-12` | 4.1.x initial 2026-06-30; latest OSS **4.1.3** | OSS end **2027-07-31** | https://api.spring.io/projects/spring-boot/generations/4.1.x |
| Spring Boot 3.3.x (до bump) | 3.3.5 на review-гілці | 3.3.x initial 2024-05-31; latest OSS patch 3.3.13 | OSS end **2025-06-30**; commercial end 2026-06-30 → **EOL OSS** | https://api.spring.io/projects/spring-boot/generations/3.3.x |
| Spring Boot 3.5.x (для порівняння) | — | initial 2025-05-31; last OSS 3.5.16 | OSS end **2026-06-30** (закінчився) | https://api.spring.io/projects/spring-boot/generations/3.5.x ; https://spring.io/blog/2026/06/25/spring-boot-3-5-16-available-now/ |
| Spring Boot 4.0.x | — | initial 2025-11-30; latest OSS 4.0.10 | OSS end **2026-12-31** | https://api.spring.io/projects/spring-boot/generations/4.0.x |
| Ollama | image `ollama/ollama:0.5.7` | тег compose | (див. Docker Hub / GitHub releases) | https://github.com/ollama/ollama/releases |
| Redpanda | `redpandadata/redpanda:v24.2.4` | v24.2.4 announced **2024-09-04** | лінія 24.2.x; проєкт уже має новіші major | https://github.com/redpanda-data/redpanda/discussions/23195 |
| React | `^19.3.1` | pin з `package.json` | https://react.dev/blog | https://react.dev/blog |
| Vite | `^8.3.4` | pin з `package.json` | https://vite.dev | https://vite.dev |
| Tailwind CSS | `^4.3.5` | pin з `package.json` | https://tailwindcss.com | https://tailwindcss.com |
| TypeScript | `~6.0.3` | pin з `package.json` | https://www.typescriptlang.org | https://www.typescriptlang.org/docs/ |
| PyTorch | ENV freeze **2.11.0+cu128** | GA **2026-03-23** | поточний minor cadence | https://pytorch.org/blog/pytorch-2-11-release-blog/ |
| ONNX Runtime | ENV **1.30.0** | GitHub release **v1.30.0** | https://github.com/microsoft/onnxruntime/releases | https://github.com/microsoft/onnxruntime/releases/tag/v1.30.0 |

## Spring Boot bump

Окрема гілка `chore/spring-boot-4.1` від `fix/review-2026-12`:
parent **4.1.3**, `mvn verify` green (137 tests). Ще **не змерджено**.
Деталі — `results_new/versions/spring_boot_bump.md`;
лог — `results_new/versions/spring_boot_4_1_verify.txt`.
