# xmobile.com.tm SLM Pipeline

## Services & Ports
| Service        | Port  | Binary/Command        |
|---------------|-------|-----------------------|
| whisper-server | 8080  | whisper.cpp           |
| llama-server   | 11434 | llama.cpp             |
| Qwen3-TTS      | 8200  | python tts_server.py  |
| This backend   | 9000  | python main.py        |

## Setup Order
1. `pip install -r requirements.txt`
2. `python setup_vectorstore.py`   # one-time: embeds all products
3. Start all 4 services (see start.sh)
4. Optionally run `python sync_db.py` via cron every hour
