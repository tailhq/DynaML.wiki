[[images/neural-network.png]]



## Feed forward neural nets
Neural networks are powerful function approximation algorithms. For a detailed introduction on Neural Networks and their many intricacies consider refering to Simon Haykin's [book](http://www.amazon.com/Neural-Networks-A-Comprehensive-Foundation/dp/B000O8QMAU). DynaML currently supports feed forward neural nets and neural committee models.

## Constructing a Neural Net
A standard feed-forward network can be created by first initializing the network architecture/graph.

```scala
val gr = FFNeuralGraph(num_inputs = 3, num_outputs = 1, 
hidden_layers = 1, List("logsig", "linear"), List(5))
```

This creates a neural network graph with one hidden layer, 3 input nodes, 1 output node and assigns sigmoid activation in the hidden layer. It also creates 5 neurons in the hidden layer.

