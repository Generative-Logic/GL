(bk2[N,+,*,i0,i1,n,k,t,X,Z,G,H]) :=
!(>[e]
	(in[e,N])
	(>[P]
		(sequence[N,+,i0,n,P])
		(>[Q]
			(classLevel[N,+,*,i0,i1,n,k,e,X,Z,P,Q])
			(>[C]
				(bk1[N,+,*,i0,i1,n,e,t,P,Q,G,C])
				!(&
					(in3[k,k,e,+])
					(downLevel[N,+,*,i0,i1,n,k,e,X,Z,C,H])
				)
			)
		)
	)
)