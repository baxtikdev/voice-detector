from __future__ import annotations
import argparse
import asyncio
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

VOICEMAIL_TEXTS = {
    "en": [
        "The person you are calling is not available. Please leave a message after the tone.",
        "The subscriber you have dialed is not available. Please try again later or leave a message.",
        "The number you have called is currently busy. Please hold or leave a message.",
        "The person you are trying to reach is not available. Please leave a message after the beep.",
        "Your call has been forwarded to voicemail. Please leave a message after the tone.",
        "The mailbox is full. Please try again later.",
        "The person you called is on the phone. Please leave a message or call back later.",
        "The wireless customer you are calling is not available. Please leave a message.",
        "The Verizon wireless customer you are calling is unavailable. Leave a message after the tone.",
        "The AT&T subscriber you dialed is not available. Please leave your message after the beep.",
        "The T-Mobile customer you called cannot be reached. Record your message after the tone.",
        "The Sprint PCS subscriber you are calling is not available. Please try your call again.",
        "The cellular customer you are calling is temporarily unavailable.",
        "Your call cannot be completed as dialed. Please check the number and try again.",
        "The number you have reached is not in service. Please check the number and dial again.",
        "The person at this number is not accepting calls at this time.",
        "The voicemail box is full and cannot accept any messages at this time.",
        "The user's mailbox is full. Please try again later.",
        "This voicemail box has not been set up yet. Please try again later.",
        "The person you are calling has a voicemail box that has not been set up.",
        "At the tone, please record your message. When you are finished, hang up or press pound.",
        "Please leave your message for the person you are calling.",
        "Record your message after the tone. To send a numeric page, press five.",
        "The person you are trying to reach is on the line with another call.",
        "All circuits are busy. Please try your call again later.",
        "Due to high call volume, your call cannot be completed. Please try again.",
        "The party you have called is away from their phone. Please try again later.",
        "This phone is currently turned off. Please try again later.",
        "The mobile phone you are calling is switched off. Please try again later.",
        "The user you are calling is currently out of the service area.",

        "Hi, you've reached my voicemail. I can't come to the phone right now. Please leave your name and number.",
        "Thank you for calling. I'm currently unavailable. Please leave a message and I'll get back to you.",
        "You have reached the voicemail of this number. Please leave a detailed message.",
        "Hello, you've reached my phone. I'm not able to take your call right now. Please leave a message.",
        "I'm sorry I can't answer the phone right now. Please leave a message after the tone.",
        "Welcome to my voicemail. Please record your message after the tone.",
        "Hello, I'm not available to take your call. Please leave a message after the tone.",
        "You've reached my voicemail. I'm unable to take your call at the moment. Please leave a message.",
        "Hi, I'm not available right now. Please leave your name, number, and a brief message.",
        "Thank you for your call. I'm currently away from my phone. Please leave a message.",
        "Hello, this is my voicemail. I'm currently unavailable to take your call.",
        "You've reached my phone. I'm sorry I missed your call. Please leave a message.",
        "Hi, I'm away from my phone at the moment. Leave a message and I'll call you back.",
        "This is my voicemail. Please leave your contact information after the beep.",
        "I'm not available to answer your call. Please leave a message with your name and number.",
        "Hello, you've reached my voicemail box. Please leave a message after the tone.",
        "Thank you for calling me. I'm currently on another line. Please leave a message.",
        "Hi there, I'm unable to answer the phone right now. Please leave your information.",
        "You've dialed my number but I cannot take your call at this time. Please leave a message.",
        "I'm currently busy and cannot answer. Please leave a detailed message after the beep.",
        "Hello, this is my personal voicemail. Leave a message and I'll return your call promptly.",
        "I apologize for missing your call. Please leave a message and I will get back to you soon.",
        "Thank you for reaching out. I'm not available, but please leave a message.",
        "Hi, I'm in a meeting right now. Please leave your message after the tone.",
        "You've reached my cell phone voicemail. I'll return your call as soon as possible.",

        "Hey, this is my voicemail. Leave me a message and I'll get back to you soon.",
        "Hi, I can't take your call right now but leave a message and I'll return your call.",
        "Sorry I missed you! Leave your name, number, and a brief message.",
        "Hi, you know what to do. Leave a message at the beep.",
        "Hey! I'm not here right now. Leave a message!",
        "What's up? I can't get to the phone. Leave a message.",
        "Hi there! I'm away from my phone. Drop me a message and I'll return your call.",
        "Sorry, I missed your call. Leave a message and I'll call you back as soon as possible.",
        "You've reached my voicemail. I'm either busy or away. Please leave a message.",
        "Yo, leave a message. I'll hit you back.",
        "Hey, it's me. I'm not around. Leave a message after the beep.",
        "Can't talk right now. Leave me a voicemail and I'll call you back.",
        "Hi! Sorry I missed your call. Leave me a message!",
        "Hey there! Leave a message and I'll get back to you when I can.",
        "I'm probably ignoring your call. Just kidding! Leave a message.",
        "Hi, I'm doing something else right now. Leave a message.",
        "Sorry, I'm busy at the moment. Leave your message after the tone.",
        "Hey! I'll call you back. Just leave a message.",
        "Can't come to the phone. You know what to do!",
        "Hi, leave me a message and I'll try to call you back soon.",
        "I'm not picking up right now. Leave a message!",
        "Hey, I'm unavailable. Drop a message and I'll reach out.",
        "Sorry I can't answer. Leave a quick message!",
        "Hi there, I'm out and about. Leave me a voicemail!",
        "I'm away from my phone. Please leave a message and I'll return your call.",
        "Hey, I missed your call. Shoot me a message!",
        "Hi, I can't chat right now. Leave your info after the beep.",
        "Sorry, not available. Leave a message please!",
        "Hey! Leave your name and number and I'll call you back.",
        "I'm not here, leave a message at the beep!",

        "Thank you for calling. Our office is currently closed. Please leave a message.",
        "You have reached customer service. All representatives are busy. Please leave a message.",
        "Thank you for calling our company. Please leave your name and number after the tone.",
        "Our business hours are Monday through Friday, 9 AM to 5 PM. Please leave a message.",
        "You have reached the sales department. Leave a message and we'll return your call.",
        "Thank you for calling. Your call is important to us. Please leave a detailed message.",
        "Hello, you've reached our main office. We're currently unavailable. Please leave a message.",
        "Thank you for contacting us. Please leave your name, number, and reason for calling.",
        "Our office is closed for the day. Please leave a message and we'll respond tomorrow.",
        "You've reached our voicemail system. Please leave a message after the tone.",
        "Hello, this is the reception desk. We're away right now. Please leave a message.",
        "Thank you for calling. All our agents are currently assisting other customers.",
        "You have reached the billing department. Please leave your account number and message.",
        "Our representatives are currently busy. Your call is important. Please leave a message.",
        "Hello, you've reached the front desk. We'll return your call shortly.",
        "Thank you for your patience. Please leave a message and someone will call you back.",
        "You've reached our answering service. Please leave your contact details.",
        "Our staff is currently unavailable. Please leave a message with your inquiry.",
        "Hello, this is the administrative office. Leave a message after the beep.",
        "You have reached technical support. Please leave your name and describe your issue.",
        "Thank you for calling our helpline. Leave a message and we'll assist you shortly.",
        "Our customer care team will return your call. Please leave your details.",
        "You've reached the appointment line. Please leave your name and preferred time.",
        "Thank you for your call. Please leave your message and a callback number.",
        "You have reached the human resources department. Please leave a message.",
        "Our team is in a meeting. Please leave a message and we'll call you back.",
        "You've reached the finance department. Please leave your name and account details.",
        "Thank you for calling. We're experiencing high call volume. Please leave a message.",
        "Hello, this is the marketing team. We'll return your call as soon as possible.",
        "You have reached our automated messaging system. Please record your message now.",

        "You have reached the office of Doctor Smith. Please leave a message.",
        "Thank you for calling our medical center. Leave your name and we'll call you back.",
        "Our clinic is currently closed. For emergencies, please call 911.",
        "You've reached the dental office. Please leave your name and appointment request.",
        "Our medical staff is with patients. Please leave a detailed message.",
        "Thank you for calling the pharmacy. Leave your prescription number and we'll call you.",
        "You have reached the counseling center. Please leave a confidential message.",
        "Our office is closed. Normal hours are Monday through Friday, 8 AM to 6 PM.",
        "You've reached the pediatric clinic. Please leave your child's name and reason for calling.",
        "Thank you for calling physical therapy. Leave a message to schedule your appointment.",

        "Hi, you've reached your real estate agent. I'm with a client. Leave a message.",
        "Thank you for calling. I'm showing a property right now. Please leave your details.",
        "You've reached the property management office. Leave a message about your rental.",
        "Hi, this is your insurance agent. Leave a message and I'll call you back.",
        "You've reached the law office. Please leave your name and case details.",
        "Thank you for calling our construction company. Leave a message for a free estimate.",
        "Hi, you've reached the landscaping service. Leave your address and we'll contact you.",
        "You've reached the cleaning service. Leave a message to schedule your appointment.",
        "Thank you for calling the auto shop. Leave your name and vehicle information.",
        "Hi, this is the moving company. Leave your details for a quote.",

        "Hello! I'm either saving the world or taking a nap. Leave a message.",
        "Hi, I'm currently on an adventure. Leave a message and I'll call you from wherever I am.",
        "You've reached my voicemail. I promise I'll call you back... eventually.",
        "Hey, I'm probably looking at my phone right now deciding whether to answer. Leave a message.",
        "Hi! I'm screening my calls. If you're important, I'll call back.",
        "This is my voicemail. Speak slowly and clearly. I'm easily confused.",
        "Hello, you've reached the voicemail of someone who doesn't like talking on the phone.",
        "I'm not here. I'm there. Where's there? Leave a message and find out.",
        "Sorry, I'm avoiding my phone today. Try again tomorrow. Or leave a message.",
        "Hi, this is yesterday's voicemail. Today's me will call you back.",
        "I'm too busy being awesome to answer. Leave a message!",
        "Hello? Just kidding, this is my voicemail. Got you! Leave a message.",
        "I'm currently out living my best life. Leave a message!",
        "You've reached my voicemail. Don't be boring. Leave an interesting message.",
        "Hi, I'm pretending my phone doesn't exist. Leave a message anyway.",
    ],
}

TTS_VOICES = {
    "en": [
        "en-US-JennyNeural",
        "en-US-GuyNeural",
        "en-US-AriaNeural",
        "en-US-AnaNeural",
        "en-US-ChristopherNeural",
        "en-US-EricNeural",
        "en-US-MichelleNeural",
        "en-US-BrianNeural",
        "en-US-EmmaNeural",
        "en-US-AvaNeural",
        "en-US-AndrewNeural",
        "en-US-RogerNeural",
        "en-US-SteffanNeural",
        "en-GB-SoniaNeural",
        "en-GB-RyanNeural",
        "en-GB-LibbyNeural",
        "en-GB-MaisieNeural",
        "en-GB-ThomasNeural",
        "en-AU-NatashaNeural",
        "en-CA-ClaraNeural",
        "en-CA-LiamNeural",
        "en-IN-NeerjaNeural",
        "en-IN-PrabhatNeural",
        "en-IE-ConnorNeural",
        "en-IE-EmilyNeural",
        "en-NZ-MitchellNeural",
        "en-NZ-MollyNeural",
        "en-SG-LunaNeural",
        "en-PH-RosaNeural",
    ],
}


async def generate_voicemail_tts(
    text: str,
    voice: str,
    output_path: Path,
    rate: str = "+0%",
    pitch: str = "+0Hz",
) -> bool:
    try:
        import edge_tts

        communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
        await communicate.save(str(output_path))
        return True
    except Exception as e:
        logger.error(f"TTS error: {e}")
        return False


async def generate_voicemail_samples(
    output_dir: Path,
    num_samples: int = 500,
) -> List[Tuple[str, str]]:
    voicemail_dir = output_dir / "voicemail"
    voicemail_dir.mkdir(parents=True, exist_ok=True)

    samples = []
    sample_idx = 0

    languages = list(VOICEMAIL_TEXTS.keys())
    samples_per_lang = num_samples // len(languages)

    for lang in languages:
        texts = VOICEMAIL_TEXTS[lang]
        voices = TTS_VOICES.get(lang, TTS_VOICES["en"])

        for i in range(samples_per_lang):
            text = random.choice(texts)
            voice = random.choice(voices)

            rate = random.choice(["-10%", "+0%", "+10%", "+5%", "-5%"])
            pitch = random.choice(["-5Hz", "+0Hz", "+5Hz", "-10Hz", "+10Hz"])

            filename = f"voicemail_{sample_idx:05d}_{lang}.mp3"
            output_path = voicemail_dir / filename

            success = await generate_voicemail_tts(
                text, voice, output_path, rate, pitch
            )

            if success:
                samples.append((str(output_path), "voicemail"))
                sample_idx += 1

                if sample_idx % 50 == 0:
                    logger.info(f"Generated {sample_idx} voicemail samples...")

            await asyncio.sleep(0.1)

    logger.info(f"Generated {len(samples)} voicemail samples")
    return samples


def download_common_voice_samples(
    output_dir: Path,
    num_samples: int = 500,
    language: str = "en",
) -> List[Tuple[str, str]]:
    human_dir = output_dir / "human"
    human_dir.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset
        import soundfile as sf

        logger.info("Loading LibriSpeech dataset...")

        dataset = load_dataset(
            "librispeech_asr",
            "clean",
            split="train.100",
            streaming=True,
        )

        samples = []
        sample_idx = 0

        for item in dataset:
            if sample_idx >= num_samples:
                break

            audio = item["audio"]
            audio_array = np.array(audio["array"], dtype=np.float32)
            sample_rate = audio["sampling_rate"]

            duration = len(audio_array) / sample_rate
            if duration < 0.5 or duration > 5.0:
                continue

            max_samples = int(2.0 * sample_rate)
            if len(audio_array) > max_samples:
                audio_array = audio_array[:max_samples]

            filename = f"human_{sample_idx:05d}.wav"
            output_path = human_dir / filename

            sf.write(str(output_path), audio_array, sample_rate)
            samples.append((str(output_path), "human"))

            sample_idx += 1

            if sample_idx % 50 == 0:
                logger.info(f"Downloaded {sample_idx} human samples...")

        logger.info(f"Downloaded {len(samples)} human samples from LibriSpeech")
        return samples

    except Exception as e:
        logger.warning(f"Could not load LibriSpeech: {e}")
        logger.info("Using synthetic human samples instead...")
        return []


async def generate_synthetic_human_samples_async(
    output_dir: Path,
    num_samples: int = 500,
) -> List[Tuple[str, str]]:
    output_dir.mkdir(parents=True, exist_ok=True)

    human_texts = [
        "Hello?",
        "Yes?",
        "Hi!",
        "Yeah?",
        "Speaking.",
        "Hey!",
        "Hi there!",
        "Yep?",
        "Yo!",
        "What's up?",

        "Who is this?",
        "Hello, who's calling?",
        "Yes, hello?",
        "Who's this?",
        "May I ask who's calling?",
        "Can I help you?",
        "What can I do for you?",

        "This is he.",
        "This is she.",
        "Speaking, how can I help?",
        "Yes, that's me.",
        "You've reached the right person.",

        "Hey, what's going on?",
        "Yo, who's this?",
        "Yeah, go ahead.",
        "I'm here, what's up?",
        "Talk to me.",

        "Uh, hello?",
        "Um, yes?",
        "Uh, who is this?",
        "Hello... who's calling?",
        "Yeah... hello?",
        "Hmm, yes?",
    ]

    samples = []
    logger.info("Generating synthetic human samples with natural speech patterns...")

    voices = TTS_VOICES["en"]

    for sample_idx in range(num_samples):
        text = random.choice(human_texts)
        voice = random.choice(voices)

        if random.random() > 0.7:
            hesitation = random.choice(["Uh... ", "Um... ", "Hmm... ", ""])
            text = hesitation + text

        if random.random() > 0.8:
            text = text + random.choice(["...", ".", ""])

        rate = random.choice(["-25%", "-20%", "-15%", "-10%", "+0%", "+5%", "+10%"])
        pitch = random.choice(["-15Hz", "-10Hz", "-5Hz", "+0Hz", "+5Hz", "+10Hz", "+15Hz"])

        filename = f"human_{sample_idx:05d}.mp3"
        output_path = output_dir / filename

        try:
            import edge_tts
            communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
            await communicate.save(str(output_path))
            samples.append((str(output_path), "human"))

            if (sample_idx + 1) % 50 == 0:
                logger.info(f"Generated {sample_idx + 1} human samples...")

        except Exception as e:
            logger.warning(f"Failed to generate human sample: {e}")

        await asyncio.sleep(0.05)

    logger.info(f"Generated {len(samples)} synthetic human samples")
    return samples


def generate_synthetic_human_samples(
    output_dir: Path,
    num_samples: int = 500,
) -> List[Tuple[str, str]]:
    return []


def convert_to_training_format(
    samples: List[Tuple[str, str]],
    output_dir: Path,
    sample_rate: int = 16000,
) -> None:
    processed_dir = output_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    manifest = []

    use_pydub = False
    try:
        from pydub import AudioSegment
        test_audio = AudioSegment.silent(duration=100)
        use_pydub = True
        logger.info("Using pydub for audio conversion")
    except Exception as e:
        logger.warning(f"pydub/ffmpeg not available: {e}")
        logger.info("Using direct file copy (MP3 files will be used as-is)")

    for idx, (path, label) in enumerate(samples):
        try:
            if use_pydub:
                from pydub import AudioSegment
                audio = AudioSegment.from_file(path)

                audio = audio.set_channels(1)
                audio = audio.set_frame_rate(sample_rate)
                audio = audio.set_sample_width(2)

                audio = audio.normalize()

                if len(audio) < 300:
                    continue

                if len(audio) > 3000:
                    audio = audio[:3000]

                output_filename = f"{label}_{idx:05d}.wav"
                output_path = processed_dir / output_filename
                audio.export(str(output_path), format="wav")

                manifest.append({
                    "path": str(output_path),
                    "label": label,
                    "duration_ms": len(audio),
                })
            else:
                manifest.append({
                    "path": path,
                    "label": label,
                    "duration_ms": 2000,
                })

            if (idx + 1) % 100 == 0:
                logger.info(f"Processed {idx + 1}/{len(samples)} samples...")

        except Exception as e:
            logger.warning(f"Error processing {path}: {e}")

    manifest_path = output_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    random.shuffle(manifest)
    train_split = int(len(manifest) * 0.8)
    val_split = int(len(manifest) * 0.9)

    splits = {
        "train": manifest[:train_split],
        "val": manifest[train_split:val_split],
        "test": manifest[val_split:],
    }

    for split_name, split_data in splits.items():
        split_path = output_dir / f"{split_name}.json"
        with open(split_path, "w") as f:
            json.dump(split_data, f, indent=2)
        logger.info(f"{split_name}: {len(split_data)} samples")

    logger.info(f"Dataset prepared: {len(manifest)} total samples")
    logger.info(f"Manifest saved to: {manifest_path}")


async def main():
    parser = argparse.ArgumentParser(description="Generate dataset for voicemail detection")
    parser.add_argument("--output-dir", type=str, default="./dataset", help="Output directory")
    parser.add_argument("--num-voicemail", type=int, default=500, help="Number of voicemail samples")
    parser.add_argument("--num-human", type=int, default=500, help="Number of human samples")
    parser.add_argument("--language", type=str, default="en", help="Language for Common Voice")
    parser.add_argument("--skip-voicemail", action="store_true", help="Skip voicemail generation")
    parser.add_argument("--skip-human", action="store_true", help="Skip human download")
    parser.add_argument("--skip-convert", action="store_true", help="Skip format conversion")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_samples = []

    if not args.skip_voicemail:
        logger.info("=== Generating Voicemail Samples ===")
        voicemail_samples = await generate_voicemail_samples(
            output_dir, args.num_voicemail
        )
        all_samples.extend(voicemail_samples)

    if not args.skip_human:
        logger.info("=== Getting Human Samples ===")
        human_samples = download_common_voice_samples(
            output_dir, args.num_human, args.language
        )

        if not human_samples:
            logger.info("=== Generating Synthetic Human Samples ===")
            human_dir = output_dir / "human"
            human_samples = await generate_synthetic_human_samples_async(
                human_dir, args.num_human
            )

        all_samples.extend(human_samples)

    if not args.skip_convert and all_samples:
        logger.info("=== Converting to Training Format ===")
        convert_to_training_format(all_samples, output_dir)

    logger.info("=== Dataset Generation Complete ===")
    logger.info(f"Output directory: {output_dir}")


if __name__ == "__main__":
    asyncio.run(main())
