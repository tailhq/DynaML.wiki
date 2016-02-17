# Configurable Data Workflows
Data _munging_ or pre-processing is one of the most time consuming activities in the analysis and modeling cycle, yet very few libraries do justice to this need. In DynaML the aim has been to make data analysis more reproducible and easy, hence designing, maintaining and improving a powerful data workflow framework is at the center of the development endeavour. In this section we attempt to give a simple yet effective introduction to the data pipes module of DynaML.

# What are DynaML Data Pipes?

At their heart data pipes in DynaML are (thinly wrapped) Scala functions. Every pre-processing workflow can be visualized as a chain of functional transformations on the data. These functional transformations are applied one after another (in fancy language _composed_) to yield a result which is then suitable for modeling/training.

As a simple motivating example think of the following operations applied on a single record of a text file.

```
"a  b  c  NA  e  f" ==> "a,b,c,NA,e,f" => "a,b,c,f"
```

In this single record in which the fields are separated by a double space, there is a missing value recorded as an `N.A` string. Cleaning this record might involve replacing the `N.A` string with an empty string. But before one does that we might want to replace the double white space separators with commas (making it easier to separate the constituents later on). Also only a subset of the columns might be of interest in model building, hence it is required to extract a (often known) subset of the total columns in a record.
