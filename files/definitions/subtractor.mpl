(subtractor[N,s,+,i0,i1,n,A,B,C,D]) :=
!(>[E]
	(notWord[N,+,i0,i1,n,B,E])
	!(&
		(rippleCarry[N,s,+,i0,i1,n,A,E,C,D])
		(in2[i0,i1,C])
	)
)