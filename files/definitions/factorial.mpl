(factorial[N,i0,s,+,*,i1,n,p]) :=
!(>[P]
	(factSeq[N,s,+,i0,i1,n,P])
	!(fold[N,s,+,*,P,i0,n,p])
)