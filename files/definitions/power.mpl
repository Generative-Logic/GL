(power[N,i0,s,+,*,i1,a,n,p]) :=
!(>[P]
	(powSeq[N,s,+,i0,i1,a,n,P])
	!(fold[N,s,+,*,P,i0,n,p])
)