class Agent:
    def __init__(self, amc, fusion, verifier):
        self.amc = amc
        self.fusion = fusion
        self.verifier = verifier
        
    def act(self, query, gt=None):
        items = self.amc.retrieve(query, k=5)
        fused = self.fusion.fuse(query, items)
        reward = self.verifier(query, fused, gt)
        return fused, reward 