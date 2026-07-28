import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from numpy.typing import NDArray
from torch.autograd import Variable
from torch.nn import TransformerEncoder, TransformerEncoderLayer

from seqenv import Seqenv


def set_learning_rate(optimizer, lr):
    """Sets the learning rate to the given value"""
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


# class Net(nn.Module):
#     """policy-value network module"""
#     def __init__(self, board_width, board_height):
#         super(Net, self).__init__()

#         self.board_width = board_width
#         self.board_height = board_height
#         # common layers
#         self.conv1 = nn.Conv1d(20, 32, kernel_size=3, padding=1)
#         self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
#         self.conv3 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
#         # action policy layers
#         self.act_conv1 = nn.Conv1d(128, 80, kernel_size=3, padding=1)
#         self.act_fc1 = nn.Linear(4*board_width*board_height,
#                                  board_width*board_height)
#         # state value layers
#         self.val_conv1 = nn.Conv1d(128, 20, kernel_size=3, padding=1)
#         self.val_fc1 = nn.Linear(board_width*board_height, 128)
#         self.val_fc2 = nn.Linear(128, 1)

#     def forward(self, state_input):
#         # common layers
#         state_input = state_input.permute(0, 2, 1)
#         x = F.relu(self.conv1(state_input))
#         x = F.relu(self.conv2(x))
#         x = F.relu(self.conv3(x))
#         # action policy layers
#         x_act = F.relu(self.act_conv1(x))
#         x_act = x_act.view(-1, 4*self.board_width*self.board_height)
#         x_act = F.log_softmax(self.act_fc1(x_act), dim=1)  #
#         # state value layers
#         x_val = F.relu(self.val_conv1(x))
#         x_val = x_val.view(-1, self.board_width*self.board_height)
#         x_val = F.relu(self.val_fc1(x_val))
#         #x_val = F.tanh(self.val_fc2(x_val))
#         x_val = torch.sigmoid(self.val_fc2(x_val))
#         # x_val = torch.tanh(self.val_fc2(x_val))
#         return x_act, x_val


class TransformerNet(nn.Module):
    def __init__(self, board_width, board_height, d_model=128, nhead=8, num_layers=2):
        super(TransformerNet, self).__init__()
        self.board_width = board_width
        self.board_height = board_height
        self.embedding = nn.Linear(board_width, d_model)
        encoder_layers = TransformerEncoderLayer(d_model=d_model, nhead=nhead)
        self.transformer = TransformerEncoder(encoder_layers, num_layers=num_layers)

        # Policy head
        self.policy_head = nn.Linear(d_model * board_height, board_width * board_height)

        # Value head
        self.value_head_fc1 = nn.Linear(d_model * board_height, 128)
        self.value_head_fc2 = nn.Linear(128, 1)

    def forward(self, state_input):
        x = self.embedding(state_input)  # Shape: (batch_size, board_height, d_model)
        # x = x.permute(1, 0, 2)  # Transformer expects (seq_len, batch_size, d_model)
        x = self.transformer(x)
        # x = x.permute(1, 0, 2)  # Back to (batch_size, board_height, d_model)

        # Policy head
        x_policy = x.flatten(1)  # Flatten all features
        # todo: replace by mask softmax
        x_policy = F.log_softmax(self.policy_head(x_policy), dim=1)

        # Value head
        x_value = x.flatten(1)
        x_value = F.relu(self.value_head_fc1(x_value))
        x_value = torch.sigmoid(self.value_head_fc2(x_value))

        return x_policy, x_value


class PolicyValueNet:
    """policy-value network"""

    def __init__(self, board_width, board_height, model_file=None, use_gpu=False):
        self.use_gpu = use_gpu
        self.board_width = board_width
        self.board_height = board_height
        self.l2_const = 1e-4  # coef of l2 penalty
        # the policy value net module
        self.policy_value_net = TransformerNet(board_width, board_height)
        if self.use_gpu:
            # self.policy_value_net = Net(board_width, board_height).cuda()
            self.policy_value_net = self.policy_value_net.cuda()

        self.optimizer = optim.Adam(
            self.policy_value_net.parameters(), weight_decay=self.l2_const
        )

        if model_file:
            net_params = torch.load(model_file)
            self.policy_value_net.load_state_dict(net_params)

    def policy_value(self, state_batch):
        """
        input: a batch of states
        output: a batch of action probabilities and state values
        """
        if self.use_gpu:
            state_batch = Variable(torch.FloatTensor(np.array(state_batch)).cuda())
            log_act_probs, value = self.policy_value_net(state_batch)
            act_probs = np.exp(log_act_probs.data.cpu().numpy())
            return act_probs, value.data.cpu().numpy()
        else:
            state_batch = Variable(torch.FloatTensor(state_batch))
            log_act_probs, value = self.policy_value_net(state_batch)
            act_probs = np.exp(log_act_probs.data.numpy())
            return act_probs, value.data.numpy()

    def policy_value_fn(self, board: Seqenv):
        """
        input: board
        output: a list of (action, probability) tuples for each available
        action and the score of the board state
        """
        # current_state = np.ascontiguousarray(board.current_state().reshape(
        #         -1, 2, self.board_width, self.board_height))  ##
        current_state = np.expand_dims(board.current_state(), axis=0)
        # current_state = board.current_state()

        legal_positions = board.availables
        if self.use_gpu:
            log_act_probs, value = self.policy_value_net(
                Variable(torch.from_numpy(current_state)).cuda().float()
            )
            act_probs = np.exp(log_act_probs.data.cpu().numpy().flatten())
        else:
            log_act_probs, value = self.policy_value_net(
                Variable(torch.from_numpy(current_state)).float()
            )
            act_probs = np.exp(log_act_probs.data.numpy().flatten())
        act_probs = zip(legal_positions, act_probs[legal_positions])
        value = value.data.cpu().numpy()[0][0]
        return act_probs, value

    def train_step(self, state_batch, mcts_probs, winner_batch, lr):
        """perform a training step"""
        # wrap in Variable
        if self.use_gpu:
            state_batch = Variable(torch.FloatTensor(np.array(state_batch)).cuda())
            mcts_probs = Variable(torch.FloatTensor(np.array(mcts_probs)).cuda())
            winner_batch = Variable(torch.FloatTensor(np.array(winner_batch)).cuda())
        else:
            state_batch = Variable(torch.FloatTensor(state_batch))
            mcts_probs = Variable(torch.FloatTensor(mcts_probs))
            winner_batch = Variable(torch.FloatTensor(winner_batch))

        # zero the parameter gradients
        self.optimizer.zero_grad()
        # set learning rate
        set_learning_rate(self.optimizer, lr)

        # forward
        log_act_probs, value = self.policy_value_net(state_batch)
        # todo: mask loss
        # define the loss = (z - v)^2 - pi^T * log(p) + c||theta||^2
        # Note: the L2 penalty is incorporated in optimizer
        value_loss = F.mse_loss(value.view(-1), winner_batch)
        policy_loss = -torch.mean(torch.sum(mcts_probs * log_act_probs, 1))
        loss = value_loss + policy_loss
        # backward and optimize
        loss.backward()
        self.optimizer.step()
        # calc policy entropy, for monitoring only
        entropy = -torch.mean(torch.sum(torch.exp(log_act_probs) * log_act_probs, 1))
        # return loss.data[0], entropy.data[0]
        # for pytorch version >= 0.5 please use the following line instead.
        return loss.item(), entropy.item()

    def get_policy_param(self):
        net_params = self.policy_value_net.state_dict()
        return net_params

    def save_model(self, model_file):
        """save model params to file"""
        net_params = self.get_policy_param()  # get model params
        torch.save(net_params, model_file)
