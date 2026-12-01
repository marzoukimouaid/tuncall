-- D-60f: the uploader asks for a second ASR pass with base Whisper (the comparison screen).
ALTER TABLE calls ADD COLUMN compare_base boolean NOT NULL DEFAULT false;
