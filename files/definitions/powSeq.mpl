(powSeq[N,s,+,i0,i1,a,n,P]) :=
(&
	(sequence[N,+,i0,n,P])
	(&
		(&
			(in[a,N])
			(in2[i0,i1,P])
		)
		(>[j,x]
			(in2[j,x,P])
			(>[]
				(inSequence[N,j,s])
				(=[x,a])
			)
		)
	)
)