"""Fun voice effects for the bot: an MP3 from the TTS goes through an ffmpeg audio filter.

ffmpeg comes from the imageio-ffmpeg package (a bundled static binary), so nothing
has to be installed system-wide. The effects are our own filter recipes, not
imitations of any real person or character.
"""
import shutil
import subprocess

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:                                         # fall back to a system ffmpeg
    FFMPEG = shutil.which("ffmpeg")

SR = 24000                                                # edge-tts MP3s are 24 kHz


def _pitch(factor: float, speed: float = 1.0) -> str:
    """Shift pitch by `factor`, then set the overall speed to `speed`."""
    return f"asetrate={int(SR * factor)},aresample={SR},atempo={speed / factor:.4f}"


# id -> (button label, preferred voice gender, ffmpeg -af chain)
EFFECTS = {
    "anime":  ("🎀 Anime",    "female", _pitch(1.28, 1.08) + ",chorus=0.7:0.9:30:0.35:0.3:2,"
                                         "treble=g=5,aecho=0.8:0.5:35:0.18"),
    "chip":   ("🐿 Chipmunk", "male",   _pitch(1.7, 1.25)),
    "giant":  ("🧌 Giant",    "male",   _pitch(0.68, 0.9) + ",bass=g=8,aecho=0.8:0.7:90:0.3"),
    "robot":  ("🤖 Robot",    "male",   "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)'"
                                         ":win_size=512:overlap=0.75,aecho=0.8:0.6:12:0.4,volume=1.6"),
    "hall":   ("🏛 Echo hall", "female", "aecho=0.8:0.85:120|260|420:0.45|0.3|0.18"),
    "radio":  ("📻 Old radio", "male",   "highpass=f=450,lowpass=f=3000,acrusher=bits=10:mode=log:aa=1,"
                                         "volume=1.8"),
    "alien":  ("👽 Alien",    "female", _pitch(0.9, 1.0) + ",flanger=delay=4:depth=6:speed=1.5,"
                                         "vibrato=f=7:d=0.5"),
    "ghost":  ("👻 Ghost",    "female", _pitch(0.93, 0.85) + ",aecho=0.8:0.9:400|800:0.35|0.2,"
                                         "tremolo=f=4:d=0.4"),
}


def available() -> bool:
    return bool(FFMPEG)


def apply(mp3: bytes, effect: str) -> bytes:
    """Run the MP3 through the effect's filter chain; returns a new MP3."""
    af = EFFECTS[effect][2]
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-af", af,
           "-ar", str(SR), "-ac", "1", "-b:a", "64k", "-f", "mp3", "pipe:1"]
    r = subprocess.run(cmd, input=mp3, capture_output=True, timeout=120)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"ffmpeg failed: {r.stderr.decode(errors='ignore')[:300]}")
    return r.stdout
