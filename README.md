# AutoDrive AI

A self-driving car simulation that runs in the browser. A small neural network, written from scratch in plain JavaScript, decides when to keep its lane, brake or change lane on a 3-lane highway. A separate safety layer can veto unsafe lane changes.

**Live demo:** https://anikx09.github.io/autodrive-ai/

No installation, libraries or server are needed. Open the link on a laptop and wait a few seconds while the network trains.

> Final-year B.Tech group project at **Galgotias University** by **Anika Saxena** and **Harsh Raj**, guided by **Dr. Ashish Kumar**.

---

## What it does

- **Neural network lane planner.** 11 inputs, 24 hidden neurons (tanh), 4 outputs (softmax): KEEP, BRAKE, LEFT, RIGHT. It is trained at page load with stochastic gradient descent (250,000 steps, learning rate 0.03) on 10,000 examples, by imitating a rule-based expert (imitation learning).
- **Safety layer.** Hard rules check the blind spot and the gaps in the target lane. They can veto a lane change the network asks for.
- **Speed control.** The Intelligent Driver Model (IDM) keeps a safe distance, plus an emergency brake when time-to-collision is below 1.6 s.
- **Traffic signals.** Stop lines, red / yellow / green phases. The car stops on red, moves off on green, and red-light violations are counted.
- **Sensors.** Lidar-style rays and blind-spot zones.
- **Dashcam.** A first-person front and rear camera with simulated detection boxes.
- **Manual mode.** Drive the car yourself, up to 252 km/h.
- **Day, sunset and night themes, and rain.**

## Results (measured in the app)

| What | Result |
|---|---|
| Test accuracy on 3,000 **unseen** samples | about 93 to 96 % (changes a little on every page load, because the network trains again each time) |
| Training accuracy | about 94 to 96 % |
| Gap between train and test | small, so the network is not just memorising |

The page shows a confusion table (what the expert said versus what the network answered) and a loss curve for training and test data.

### Safety layer test

The **Run safety test** button drives identical traffic (same random seeds) with the safety layer ON and OFF, in heavy traffic, with normal sensors and with noisy sensors. It runs 8 drives of 3 minutes per column.

Typical result:

| | Normal sensors, ON | Normal sensors, OFF | Noisy sensors, ON | Noisy sensors, OFF |
|---|---|---|---|---|
| Collisions | 0 | 0 | 0 | about 25 |

With normal sensors the trained network is already safe. When its side-sensor readings are noisy, it makes unsafe lane changes and collisions appear. With the safety layer ON, these collisions do not happen. Exact numbers vary because the traffic is random.

## Controls

| Key | Action |
|---|---|
| M | Switch between AI and manual driving |
| Arrow keys / WASD | Drive in manual mode (in AI mode, Up / Down change the cruise speed) |
| C | Front / rear camera |
| T | Theme: day, sunset, night |
| X | Rain on / off |
| O | Add an obstacle in front |
| H | Show / hide the sensors |
| V | Safety layer on / off |
| N | Sensor noise on / off |
| Space | Pause |
| R | Reset |

The buttons under the road do the same things, plus three scenarios: stalled car, blocked lanes and a fast car passing. The **Traffic** slider changes the traffic density.

## How it works

1. **Expert.** A rule-based function decides the right action from 11 numbers (gaps, relative speeds, blind-spot distance, own speed).
2. **Training data.** Random traffic situations are generated and labelled by the expert.
3. **Network.** The network learns to copy the expert (forward pass, softmax, cross-entropy loss, backpropagation, SGD).
4. **Driving.** Each frame, the network proposes an action. The safety layer checks lane changes. The IDM controls speed.
5. **Evaluation.** 3,000 new situations, never used for training, measure the real accuracy.

## Run it on your computer

1. Download or clone this repository.
2. Open `index.html` in a browser, or use the VS Code **Live Server** extension.

## Files

```
index.html   page layout and dashboard
style.css    styling
script.js    neural network, simulation, sensors, camera, tests
```

## Limitations

- The expert is rule-based, so the network learns the rules and not real human driving. The accuracy measures how well it copied the expert.
- The dashcam is simulated. Detection boxes use exact positions from the simulation plus an invented confidence. This is not real computer vision.
- "Noisy sensors" is a simulated error added to the network's side-sensor inputs. The safety layer's blind-spot check is treated as a separate, direct measurement.
- In the safety test, "safety layer" means the lane-change check. The emergency brake stays on in both settings.
- The world is 2D, there are no pedestrians, and the traffic signals are simple timers.

## Future work

- Speed-limit signs.
- Pedestrians at crosswalks.
- Make the car slow down when rain or night lowers the camera confidence.
- Train from real driving data or with reinforcement learning.
- Replace the simulated camera with a real object detector.

## Tech

Plain HTML, CSS and JavaScript (canvas). No libraries and no build step.
