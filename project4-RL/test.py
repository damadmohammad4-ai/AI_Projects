import gymnasium as gym
import numpy as np

def updating_statevalue(state_num):
    updating_stateindex = state_num
    state_static_reward = state_theta_array[updating_stateindex] ** 2 + 0.1
    actions = np.arange(-2, 2.1, 0.1)
    state_rewards = 1 * (0.001 * actions ** 2 + state_static_reward)
    max_state_value = -999999
    action_index = -1
    for i in range(len(state_rewards)):
        if actions[i] < 0:
            if updating_stateindex == 12:
                action_value = 0.8 * (state_rewards[i] + Gamma * state_values_array[11]) + 0.2 * (state_rewards[i] + Gamma * state_values_array[0])
            else:
                action_value = 0.8 * (state_rewards[i] + Gamma * state_values_array[updating_stateindex - 1]) + 0.2 * (state_rewards[i] + Gamma * state_values_array[updating_stateindex + 1])
            if action_value > max_state_value:
                max_state_value = action_value
                action_index = i
        elif actions[i] > 0:
            if updating_stateindex == 12:
                action_value = 0.2 * (state_rewards[i] + Gamma * state_values_array[11]) + 0.8 * (state_rewards[i] + Gamma * state_values_array[0])
            else:
                action_value = 0.2 * (state_rewards[i] + Gamma * state_values_array[updating_stateindex - 1]) + 0.8 * (state_rewards[i] + Gamma * state_values_array[updating_stateindex + 1])
            if action_value > max_state_value:
                max_state_value = action_value
                action_index = i
        else:
            if updating_stateindex == 12:
                action_value = 0.5 * (state_rewards[i] + Gamma * state_values_array[11]) + 0.5 * (state_rewards[i] + Gamma * state_values_array[0])
            else:
                action_value = 0.5 * (state_rewards[i] + Gamma * state_values_array[updating_stateindex - 1]) + 0.5 * (state_rewards[i] + Gamma * state_values_array[updating_stateindex + 1])
            if action_value > max_state_value:
                max_state_value = action_value
                action_index = i
    state_values_array[updating_stateindex] = max_state_value
    state_policy_array[updating_stateindex] = np.round(actions[action_index])

env = gym.make("Pendulum-v1", render_mode="human")
state_theta_array = np.zeros(13)
for state_num in range(13):
    if state_num < 7:
        state_theta_array[state_num] = 2 * np.pi * state_num / 13
    else:
        state_theta_array[state_num] = -(2 * np.pi * (13 - state_num) / 13)
state_values_array = np.zeros(13)
state_values_array[0] = 1000
Gamma = 0.9
state_policy_array = np.zeros(13)
for updating_state_values_stagenum in range(100):
    if updating_state_values_stagenum == 0:
        continue
    if updating_state_values_stagenum < 6:
        updating_statevalue(updating_state_values_stagenum)
        updating_statevalue(13 - updating_state_values_stagenum)
        i = updating_state_values_stagenum - 1
        while i != 0:
            updating_statevalue(i)
            i -= 1
        i = 13 - updating_state_values_stagenum + 1
        while i != 13:
            updating_statevalue(i)
            i += 1
    else:
        k = 0
        while k != 6:
            updating_statevalue(6 - k)
            updating_statevalue(7 + k)
            k += 1
tot_reward = 0
observation, info = env.reset()
theta = np.arctan2(observation[1], observation[0])
state_num = 0
if theta > 0:
    state_num = np.round(theta / (2 * np.pi / 13))
elif theta < 0:
    state_num = 13 - np.round((-1 * theta) / (2 * np.pi / 13))
    if state_num == 13:
        state_num = 0
else:
    state_num = 0
while True:
    action = np.array([state_policy_array[int(state_num)]])
    observation, reward, terminated, truncated, info = env.step(action)
    tot_reward += reward
    if terminated or truncated:
        break
    theta = np.arctan2(observation[1], observation[0])
    state_num = 0
    if theta > 0:
        state_num = np.round(theta / (2 * np.pi / 13))
    elif theta < 0:
        state_num = 13 - np.round((-1 * theta) / (2 * np.pi / 13))
        if state_num == 13:
            state_num = 0
    else:
        state_num = 0
print(f'total reward : {tot_reward}')
env.close()