import os

import settings
from naqaa.clean import export_removed

if settings.METHOD == "classic":
    from naqaa.clean import clean_file_classic
    result = clean_file_classic(settings.INPUT_FILE, settings.OUTPUT_FILE, settings.PAUSE_SECONDS, settings.RESEMBLYZER_LIMIT, settings.ECAPA_LIMIT, settings.USE_ECAPA)
else:
    from naqaa.clean import clean_file
    from naqaa.detect import Tuning
    tuning = Tuning(pause=settings.PAUSE_SECONDS, remove_audience=settings.REMOVE_AUDIENCE, pause_fill=settings.PAUSE_FILL, use_sound_type=settings.USE_SOUND_TYPE_MODEL)
    if settings.SAFER_MODE:
        tuning.make_safer()
    result = clean_file(settings.INPUT_FILE, settings.OUTPUT_FILE, tuning, video=settings.VIDEO_OUTPUT)

if settings.MAKE_REVIEW_CLIPS:
    decisions = os.path.splitext(os.path.join(os.path.dirname(settings.INPUT_FILE), result["output"]))[0] + "_decisions.json"
    clips = export_removed(settings.INPUT_FILE, decisions)
    print(f"Review clips: {len(clips)}")
