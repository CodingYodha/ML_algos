from pydub import AudioSegment

def m4a_to_wav(m4a_path, wav_path):
    # Load .m4a audio file
    audio = AudioSegment.from_file(m4a_path, format="m4a")
    
    # Export as .wav file
    audio.export(wav_path, format="wav")
    print(f"Converted {m4a_path} to {wav_path}")

# Example usage
input_m4a = "input_audio.m4a"
output_wav = "output_audio.wav"
m4a_to_wav(input_m4a, output_wav)
