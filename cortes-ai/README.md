# Cortes AI

Cole o link de um vídeo → o sistema baixa, transcreve, escolhe os melhores momentos,
corta em 9:16 e queima legendas animadas (palavra por palavra) prontas para TikTok, Reels e Shorts.

## Instalação (uma vez)
1. **Python 3.10+** — https://python.org (no Windows marque "Add Python to PATH").
2. **FFmpeg** — Windows: `winget install ffmpeg` · Mac: `brew install ffmpeg` · Linux: `sudo apt install ffmpeg`.
3. (Opcional, recomendado) **Chave da API do Claude** para a IA escolher os cortes, gerar títulos, legendas de post e hashtags.
   Crie em https://console.anthropic.com e defina a variável:
   - Windows: `setx ANTHROPIC_API_KEY "sua-chave"` (feche e reabra o terminal)
   - Mac/Linux: `export ANTHROPIC_API_KEY="sua-chave"`
   Sem a chave, funciona em **modo local** (escolhe por energia do áudio, ritmo de fala e palavras-gancho).

## Uso
- Windows: dê dois cliques em `iniciar.bat` · Mac/Linux: `./iniciar.sh`
- Abra http://localhost:8000, cole o link (YouTube, Twitch, Instagram, TikTok…) ou envie um arquivo, e clique **Gerar cortes**.
- Cada corte vem com: MP4 vertical legendado, arquivo .srt, título, motivo da escolha, nota e texto pronto para o post.

## Ajustes (variáveis de ambiente)
| Variável | Padrão | Para quê |
|---|---|---|
| `WHISPER_MODEL` | `small` | `base` = mais rápido · `medium`/`large-v3` = transcrição mais precisa (mais lento) |
| `CLAUDE_MODEL` | `claude-opus-5-5` | modelo usado para escolher os cortes |
| `SUB_FONT` | `Montserrat ExtraBold` | fonte da legenda (instale a fonte no sistema) |

Com GPU NVIDIA + CUDA a transcrição fica várias vezes mais rápida (detectado automaticamente).
Os arquivos gerados ficam em `jobs/`.

## Aviso
Republique apenas conteúdo que você tem permissão para usar (muitos podcasts liberam cortes com crédito).
Sempre credite o criador original.
