(eqComparator[N,s,+,i0,i1,n,A,B,E]) :=
!(>[X]
	(xnorWord[N,+,i0,i1,n,A,B,X])
	!(&
		(andChain[N,s,+,i0,i1,n,X,E])
		(in2[i0,i1,E])
	)
)