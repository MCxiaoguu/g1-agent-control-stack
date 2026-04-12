# Setup

1. Create conda env

```bash
conda create -y -n g1-agent python=3.12
conda activate g1-agent
```

2. Install the Unitree SDK

```bash
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
git clone https://github.com/eclipse-cyclonedds/cyclonedds -b releases/0.10.x 
cd cyclonedds && mkdir build install && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=../install
cmake --build . --target install
cd ~/unitree_sdk2_python
export CYCLONEDDS_HOME=~/cyclonedds/install
pip install -e .
```

3. Install Lerobot with Dex3 support

```bash
git clone git@github.com:owenonline/lerobot.git
cd lerobot
conda install -c conda-forge "pinocchio>=3.0.0,<4.0.0"
python -m pip install -e '.[unitree_g1]'
```

4. Install agent dependencies

```bash
sudo apt-get update
sudo apt-get install libportaudio2
pip install -r requirements.txt
```

# Running the agent

1. Run the G1 server

```bash
conda activate g1-agent
cd lerobot
python src/lerobot/robots/unitree_g1/run_g1_server.py --camera --dex3
```

The output should look like this:

```
Camera server started on port 5555 (device 4)
Dex3-1 hand DDS channels initialized
bridge running (lowstate -> zmq, lowcmd -> dds)
```

2. Run the agent

```bash
source .env # ensure OPENAI_API_KEY and GEMINI_API_KEY are set
python run_agent.py --replan-time 2.0
```