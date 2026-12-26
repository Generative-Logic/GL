(carryCell[i0,i1,g,p,c,y]) :=
!(>[t]
	(andGate[i0,i1,p,c,t])
	!(orGate[i0,i1,g,t,y])
)