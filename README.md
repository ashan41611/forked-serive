# Media-Processor

Takes in videos, Gives out translated text from any to any language

## Getting started

- Clone media-processor repo
- Add directory of shared storage folder into docker compose file
- Put in nexus simplitech login and password in .netrc file
- Place netrc file in same dir as dockerfile in splitter, diarizer and all other containers
- In .env file put:
  - API-key for OPENAI_API_KEY
  - HUGGINGFACE_AUTH_TOKEN required for pyannote speaker diarization 3.1
  - IP address of deployment machine URL with request manager's exposed port(e.g. http://10.0.0.192:8010)
  - IP address of deployment machine URL_ONLY (e.g. http://10.0.0.192)
  - HOST_MOUNT_DIR="Directory where mount folder present eg: '/home/saad/Desktop/shared_storage'"
    (This directory will have the mount folder)
  - HOST_REPO_DIR="Directory where repo cloned eg: '/home/saad/Desktop/git_lab'"
    (This directory will have the media-processor folder)
  - Model = "open ai mopdel to use"
  - LOGGING_LEVEL="DEBUG"
  - REQUEST_MANAGER_PORT = 8010
  - SPLITTER_PORT = 5001
  - VOICE_ACTIVITY_DETECTOR_PORT = 5002
  - LM_TRANSCRIBER_PORT = 5012
  - TRANSCRIBER_PORT = 5003
  - EMOTION_PORT = 5005
  - TRANSLATION_PORT = 5004
  - MAMRS_PORT = 5006
  - TTS_PORT = 5007
  - SYNCHRONIZATION_PORT = 5008
  - LIPSYNC_PORT = 5009
  - UPSCALE_PORT = 5010
  - IP address of where to send status reports, whole process response, edit response
    (URL_FOR_STATUS_REPORTS, URL_FOR_WHOLE_RESPONSE, URL_FOR_EDIT_TRANSLATION)
    URL_FOR_STATUS_REPORTS ="http://10.0.0.164:8021"
    URL_FOR_WHOLE_RESPONSE ="http://10.0.0.164:8021"
    URL_FOR_EDIT_TRANSLATION ="http://10.0.0.164:8021"
  - BACKEND_POST_EDIT_RESPONSE=/core/video-segment/edit_response_from_ai/
  - BACKEND_POST_WHOLE_RESPONSE=/core/video-segment/video_segment_parse/
  - BACKEND_POST_STATUS_REPORTS = /core/video/update_video_status_ai/

- Run docker compose
- Upload videos into shared storage, send request to request manager(PORT:- 8010) and get dubbed video 
- (27 min for 40 min episode for single target language)

## Request Structure

```
{
  "priority": int,
  "organization_id": int,
  "project_id": int,
  "video_id": int,
  "video_name": "string",
  "video_extension": "string",
  "video_path": "string",
  "source_language": "string",
  "target_languages": List[str],
}
```

- "video_name" is expected to not contain any dots (".").
- "video_extension" should be a string like .mp4, .mov.
- "target_languages" is a list of strings
- Use ISO language code for target languages (http://www.lingoes.net/en/translator/langcode.htm)
  i.e. Arabic = ar, English = en, Russian = ru

## Stech.ai
# forked-serivess
# forked-serivess
