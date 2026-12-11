from pylab import *

class BeamShappingAttenuator:
    def __init__(self):
        self.patterndiff = zeros(2)
        self.slmpowdiff = zeros(2)
    
    def FindAttenuation(self, SLMpowAv, PatternpowAv):
        '''
        It work out where to scatter power in other to get the desired power ratio between pols
        
        IN:
            SLMpowAv (input): array dimension 2 [H, V] --> Power avaliable on each arm of the SLM (each pol) in linear units
            PatternpowAv (input): array dimension 2 [H, V] --> Power desired on each arm of the SLM in linear units
        OUT:
            Attenuation (output): attenuation in dB to be applied
            Attenuation Index (output): where to apply the attenuation (H or V - 0 or 1)    
            
        '''
        #Make sure they are 0
        self.patterndiff.fill(0)
        self.slmpowdiff.fill(0)
        
        powdiffpattern, pattIdx = self.power_offset(PatternpowAv)
        self.patterndiff[pattIdx] = powdiffpattern
        
        powdiffslm, slmIdx = self.power_offset(SLMpowAv)
        self.slmpowdiff[slmIdx] = powdiffslm
        
        return self.calcAttenuation(self.slmpowdiff, self.patterndiff)
            
    @staticmethod
    def calcAttenuation(slm, pattern):
        diff = pattern - slm
        attout = diff[0] - diff[1]
        if attout < 0:
            attidx = 0 # Attenuate H
        else:
            attidx = 1 # Attenuate V
        return(abs(attout), attidx)

    @staticmethod
    def power_offset(powerSet):
        Mmax = powerSet.max()
        Mmin = powerSet.min()
        powerOffset = 10*log10(Mmax / Mmin) #Offset in dB between set of power
        Idx = where(powerSet == Mmax)[0][0] #Which element was the largest
        return(powerOffset, Idx) 