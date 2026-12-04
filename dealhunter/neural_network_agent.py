"""The deep neural network pricer (week 8). Used only if trained weights exist at NN_WEIGHTS."""

from .agent import Agent
from .config import Settings, get_settings


class NeuralNetworkAgent(Agent):
    name = "Neural Network Agent"
    color = Agent.MAGENTA

    def __init__(self, settings: Settings | None = None):
        from .deep_neural_network import DeepNeuralNetworkInference

        self.settings = settings or get_settings()
        self.log("Neural Network Agent is initializing")
        self.neural_network = DeepNeuralNetworkInference()
        self.neural_network.setup()
        self.neural_network.load(str(self.settings.nn_weights))
        self.log("Neural Network Agent is ready and weights are loaded")

    def price(self, description: str) -> float:
        self.log("Neural Network Agent is starting a prediction")
        result = self.neural_network.inference(description)
        self.log(f"Neural Network Agent completed - predicting ${result:.2f}")
        return result
