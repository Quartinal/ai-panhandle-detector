### AI Panhandle Detector
An AI panhandle detector written in Python that works for any state (not just US), country, province, set of states, or set of provinces! Try it with Alaska or West Virginia! See the results :)

To **run**:

```shell
sudo pip install -r requirements.txt
```

```shell
python -m data.render
```

```shell
python train.py
```

Then try it out!

```shell
python infer.py ./examples/ak/ak.png --cam
```