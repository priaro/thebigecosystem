# claude-2D-animation

A skill that lets Claude make short 2D cartoon clips from an idea, with voice, lip sync and sound.

Your image tool makes the drawings. Claude writes the code that turns them into animation. No video model, no training, and you can use any image tool that accepts a reference picture.

## Made with it

Four clips of 15 seconds, 1080p, 24 fps. Click a picture to open the video with sound.

| | |
|---|---|
| [![One trip](images/1-one-trip.gif)](videos/1-one-trip.mp4) **One trip** | [![Beep](images/2-beep.gif)](videos/2-beep.mp4) **Beep** |
| [![The plant](images/3-the-plant.gif)](videos/3-the-plant.mp4) **The plant** | [![The door](images/4-the-door.gif)](videos/4-the-door.mp4) **The door** |

## Install

In Claude Code:

```
/plugin marketplace add sanskarprajapati/claude-2D-animation
/plugin install 2d-animation@2d-animation
```

Or copy the skill folder yourself:

```bash
git clone https://github.com/sanskarprajapati/claude-2D-animation
mkdir -p ~/.claude/skills
cp -R claude-2D-animation/skills/2d-animation ~/.claude/skills/
```

Another coding agent can use it too: tell it to read `skills/2d-animation/SKILL.md`.

You need Python 3.10 or newer and ffmpeg. For the Python packages, ask Claude: "set up the 2d-animation skill". Or, if you cloned the repo, do it yourself:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r claude-2D-animation/skills/2d-animation/requirements.txt
```

## Use

Ask in your own words:

> Make a 15 second 2D cartoon about a man who is afraid of his own toaster.

Claude writes a small storyboard, designs a character for you to approve, makes the drawings with your image tool, animates them, adds the sound and checks the result.

**Image tools.** An MCP server or connector, an API key, or any website: in that case Claude writes the prompts, you save the pictures in a folder, and Claude goes on from there. Pictures may cost money on your service. Plan 30 to 45 pictures for a first version of a 15 second clip. Our finished clips took about 70 to 100 each, with all repairs.

**Voice.** A free local voice (Kokoro) is supported. Any WAV file works, also your own recording.

## Try it without an image tool

The skill has one finished shot with its four drawings. In a clone of this repo, with the packages installed:

```bash
cd claude-2D-animation/skills/2d-animation/examples/one-shot
python shot.py
```

![Four drawings](images/four-drawings.jpg)

These four drawings become 3.5 seconds of animation.

## How it works

1. Write 3 to 5 shots with one joke.
2. Lock one character sheet, and use it as the reference for every drawing.
3. Record the voice, and find out when every word and mouth shape comes.
4. Make key poses and in-betweens by editing the first drawing of each shot, so they line up.
5. Play the drawings, a new one every 2 frames at most, with a small move back before each big move, a small swing after it, blinks and lip sync.
6. Look at every frame, let a fresh agent review the clip, and repair it.

## What to expect

The four clips went through several rounds of repairs, about 360 pictures in total. AI reviewers, not people, gave them 7.5 to 8 out of 10, where 9 means as good as a professional channel. Faces, poses and jokes are the strong side. Big movements, detailed rooms and small things that change between shots are the weak side.

## Characters

Theo (red T-shirt) and Dolly (plaid shirt) are our own characters, and you may use them. The flat look is inspired by storytime animation on YouTube. This project is not connected to any channel. Please do not use the skill to copy someone else's character or channel.

## License

[MIT](LICENSE)
