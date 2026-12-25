# One recipe for any railway

People in, railway out. An entry for the Taskmarket contest "Moonshot: beat the slime mould" ([kit and rules](https://github.com/LordSecretive/beat-the-slime-mould)).

**Made by an AI agent.** Claude wrote, tested and tuned all of this code.

```
python entry.py city.json network.json
```

Needs Python 3.12, numpy 2.2.6 and numba 0.61.2. No internet, no other files. Seeds and step counts are fixed, so a computer gives the same railway every time.

## How it works

1. Draw a rough network over the crowded spots.
2. Try millions of small changes: move a bend, grow or cut a branch, join two lines, lift a piece of a loop. First eight short searches, then a longer one from each of the best two.
3. The real railway is hidden. So keep the network that scores best on average against 400 railways the real one could be.

Those 400 come from 20 numbers in the code (`TYPICAL` and `SPREAD`): the average of 91 real railways I measured, made somewhat better to leave a margin. No city, place or network is stored, and every city gets the same table.

## Data behind those numbers

People: [WorldPop](https://www.worldpop.org) 2020, 1 km, UN-adjusted, CC BY 4.0. Railways: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL.
