## Configurable Data Workflows
Data _munging_ or pre-processing is one of the most time consuming activities in the analysis and modeling cycle, yet very few libraries do justice to this need. In DynaML the aim has been to make data analysis more reproducible and easy, hence designing, maintaining and improving a powerful data workflow framework is at the center of the development endeavour. In this section we attempt to give a simple yet effective introduction to the data pipes module of DynaML.

## What are DynaML Data Pipes?

At their heart data pipes in DynaML are (thinly wrapped) Scala functions. Every pre-processing workflow can be visualized as a chain of functional transformations on the data. These functional transformations are applied one after another (in fancy language _composed_) to yield a result which is then suitable for modeling/training.


### Creating an arbitrary pipe

As we mentioned earlier a DynaML pipe is nothing but a thin wrapper around a scala function.
Creating a new data pipe is very easy, you just create a scala function and give it to the ```DataPipe()``` object.

### Extending the API

The pipes API is very lightweight, its major contribution is providing the ability to compose a chain of arbitrary number of functions in order to create a composite transformation which yields the required objectives. To extend the API simply extend the base trait ``` DataPipe[Source, Destination]```

```scala
/**
  * @author mandar2812 on 18/11/15.
  *
  * Top level trait representing an
  * abstract pipe that defines a transformation
  * between two data types, i.e. [[Source]] and [[Destination]]
  * */
trait DataPipe[Source, Destination] {
  def run(data: Source): Destination

  /**
    * Represents the composition of two
    * pipes, resulting in a third pipe
    * Schematically represented as:
    *
    * [[Source]] -> [[Destination]] :: [[Destination]] -> [[Further]] ==
    * [[Source]] -> [[Further]]
    *
    * */
  def >[Further](that: DataPipe[Destination, Further]):
  DataPipe[Source, Further] = {
    val runFunc = (d: Source) => that.run(this.run(d))
    DataPipe(runFunc)
  }
}
```

Some useful sub-traits are defined as follows.

- Parallel Pipe

```scala
trait ParallelPipe[Source1, Result1, Source2, Result2]
  extends DataPipe[(Source1, Source2), (Result1, Result2)] {
}
```

- Bifurcation Pipe

```scala
trait BifurcationPipe[Source, Result1, Result2]
  extends DataPipe[Source, (Result1, Result2)] {
}

```

- Side Effect Pipe

```scala

trait SideEffectPipe[I] extends DataPipe[I, Unit] {
}
```

## Useful Links

### DynaML API

* [DynaML library pipes](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.pipes.DynaMLPipe$)

* [Pipes package](http://mandar2812.github.io/DynaML/target/site/scaladocs/index.html#io.github.mandar2812.dynaml.pipes.package)

